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
"""HIP/JIT kernel backend for the v2 EP op.

Same surface as the FlyDSL backend (``EpDispatchCombineOpFlyDSL``): same
constructor, same ``dispatch``/``combine`` signatures and return shapes, same
routing handle. What differs is where the kernels come from, and which configs
can be served -- everything out of range is rejected at CONSTRUCTION rather than
at launch.

Two paths live here, selected by ``cfg.is_internode`` (world_size larger than
gpu_per_node; there is no kernel_type enum on the v2 side), and two kernel
families switched on by the op, because each needs host resources the v2
kernels do not: ``cfg.async_ll`` (split send/recv over ccoSdma or GDA) and
``cfg.v2_sdma`` (one node, every byte by SDMA into the v2 recv views):

* intranode -- one dispatch kernel and one combine kernel (a gather; on
  gfx942/gfx950 also the quantized and unquantized scatters, on gfx125x the push),
  a bf16/fp32/fp8/fp4 dispatch and a bf16/fp32 combine, one plan compiled per
  (block, warp) the tuning schedule can select. On gfx942/gfx950 it also serves
  local_expert_count and bf16 StdMoE.
* internode -- a sequence of separately compiled passes over the
  ``internode_regions`` arena and a device communicator: copystaging +
  dispatch for a round of dispatch, combinesync + combine + combineall for a
  round of combine (combinesync is skipped when the input already is
  ``combine_in_view()`` and no weights are folded). Gather only, bf16/fp32/fp8 on either
  leg, plus packed fp4 dispatch with bf16/fp32 combine. FP4 combine is not
  supported. "v2" and "v2_ll" are two distinct kernel families rather than
  a runtime branch: ``cfg.internode_kernel`` (auto | v2 | v2_ll) says which are
  compiled, and only "auto" compiles both and chooses per launch, at
  ``cfg.internode_auto_ll_max_tokens``. ``hip_tuning_configs.resolve_schedule``
  resolves both paths to the same kernel configurations before plans are built.
  Internode geometry changes reuse the compiled module; each plan retains its
  own grid, block and RDMA split.
  No other backend implements internode.

Imports ``ep_plans`` (the C++/JIT plans) but never flydsl, so it works where
FlyDSL is not installed.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import logging
import math
import os
import re
from typing import NamedTuple

import torch

from mori.metrics import note_uncounted
from mori.ops import utils as _gpu
from mori.tensor_utils import from_gpu_ptr

from . import ep_plans as cb
from . import hip_tuning_configs as tuning
from .dispatch_combine_op import _PUSH_QUANT_TYPES, EpDispatchCombineOp, KernelSet
from .quant_types import is_gfx125x_arch, resolve_quant_type
from .internode_regions import (
    CHUNK_TOKENS,
    asyncll_regions,
    asyncll_reserve_words,
    asyncll_seg_layout,
    asyncll_seg_words,
    internode_regions,
)
from .symm_arena import SymmArena
from .v2_sdma_regions import (
    arena_per_rank_vmm,
    v2sdma_per_rank_vmm,
    v2sdma_regions,
    v2sdma_words,
)

logger = logging.getLogger(__name__)


def _check_ranks_agree(cfg, remedy=None, **settings):
    """Raise when ranks disagree on op-wide settings their kernels must share.

    Every rank must agree on MORI_EP_DISABLE_RDMA_ATOMICS, and atomic-free ops
    also on the drained QP count, which their dispatch pieces and combine
    barrier slots follow; a rank that differs reads a piece before it lands or
    waits on the wrong slot. Checked through torch.distributed when its default
    group is exactly this op's ranks; skipped otherwise.
    """
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return
    if dist.get_world_size() != cfg.world_size:
        return
    mine = tuple(sorted(settings.items()))
    gathered = [None] * cfg.world_size
    dist.all_gather_object(gathered, mine)
    differ = {rank: dict(g) for rank, g in enumerate(gathered) if g != mine}
    if differ:
        raise ValueError(
            f"mori ep v2: ranks disagree on {dict(mine)} (this rank "
            f"{dist.get_rank()}); differing ranks: {differ}. "
            + (
                remedy
                or "Set MORI_EP_DISABLE_RDMA_ATOMICS, the tuning table, "
                "active_qp_counts and MORI_EP_*_GEOM the same on every rank."
            )
        )


# segment_error_flags() bits.
SEGMENT_ERR_OVERFLOW = 1
SEGMENT_ERR_MISMATCH = 2
# EpInterNodeArgs.segStride bit 63: the op has the segmented layout, so compact
# rounds on it still exchange the mode word (asyncll::kSegCapableBit).
SEG_CAPABLE_BIT = 1 << 63

# C++ offset-argument stem -> arena region name. The C++ side names the offsets
# after its own EpArgs fields (offTokOff -> "tokOff"); the region names match the
# FlyDSL op's, and so do the sizes EXCEPT out_scales -- this backend pads the row,
# FlyDSL does not. The sizes come from the plans (region.<stem> in their info,
# EpRegion* in ep_cfg.hpp): size an arena with ep_plans.arena_regions().
_REGIONS = {
    "tokOff": "tok_off",
    "recvNum": "recv_num",
    "recvToSrc": "recv_to_src_token",
    "outIdx": "out_idx",
    "outWts": "out_wts",
    "dispOut": "disp_out",
    "outTok": "out_tok",
    "xdb": "cross_device_barrier",
    "outScales": "out_scales",  # only laid out when scales are on; binds to 0 otherwise
    "fwdMap": "fwd_map",
}

_LL_REGIONS = dict(
    _REGIONS,
    recvNum="ll_recv_num",
    recvToSrc="ll_recv_to_src_token",
    outIdx="ll_out_idx",
    outWts="ll_out_wts",
    dispOut="ll_disp_out",
    outTok="ll_out_tok",
    outScales="ll_out_scales",
)

_LL_SPEC = ("ll128",)

# Only what EpDType enumerates -- fp16 is absent because plan_api.DTYPES has no code
# for it, and advertising it here would alias onto another one. Dispatch only copies,
# so any fixed-width type transports; combine sums, so it needs an arithmetic one.
_DISPATCH_DTYPES = {
    torch.bfloat16: 2,
    torch.float32: 4,
    torch.float8_e4m3fn: 1,
    torch.float8_e4m3fnuz: 1,
    torch.float4_e2m1fn_x2: 1,  # nominal: cfg.token_nbytes is what sizes buffers
}
_COMBINE_DTYPES = {torch.bfloat16: 2, torch.float32: 4}
# Must match EpScaleAlign in include/mori/ops/dispatch_combine_v2/ep_cfg.hpp.
_SCALE_ALIGN = 128

# Which tuning-table dtype column a dispatch dtype reads.
_FP8_TUNING_DTYPES = (torch.float8_e4m3fnuz, torch.float8_e4m3fn)


# SDMA queues per GPU pair that a PART is known to fit, when AsyncLL would
# otherwise ask for one per peer. Only parts that CANNOT hold the full eight
# belong here; everything else keeps the peer count.
#
# Keyed on the model (mori.ops.utils.detect_model, i.e. the PCI device id), not
# the arch: MI300X, MI325X and MI308X are all gfx942, and only MI308X is short of
# engines. Its xGMI engines fold to the even ids {2,4,6} and ROCr's own blit
# queues take part of that, so three is what a pair fits -- asking for eight on
# 8xMI308X returns HSAKMT_STATUS_NO_MEMORY from hsaKmtCreateQueueExt and anvil
# exit()s the process; with three the AsyncLL suite passes there. anvil singles
# MI308X out the same way (AnvilLib::isMi308x, DID 0x74A2). Capping all of gfx942
# would have held MI300X and MI325X, which have the full set, to three as well.
_ASYNCLL_SDMA_QUEUE_CAP = {"mi308x": 3}

# Per device: how many live own-queue ops (AsyncLL, v2_sdma) use each queue offset.
_ASYNCLL_QUEUE_OFFSET_USERS = collections.defaultdict(collections.Counter)


def _take_sdma_queue_offset(
    device_index: int, num_queues: int, step: int = 1, span=(0,)
) -> tuple[int, tuple[int, ...]]:
    """(offset, the offsets it occupies): the multiple of `step` whose queues live
    ops use least, lowest on a tie.

    An op at offset o sends to peer p on queue (p + o + d) % num_queues, d in
    `span`: (0,) for AsyncLL; (-1, 0, 1) for v2_sdma with an even count, whose pair
    q, q ^ 1 holding p + o meets an AsyncLL op at o - 1 or o + 1 at every other
    peer. close() gives the offsets back. More live ops than queues share one:
    slower, still correct.
    """
    users = _ASYNCLL_QUEUE_OFFSET_USERS[device_index]

    def held(o):
        return tuple(sorted({(o + d) % num_queues for d in span}))

    offset = min(
        range(0, num_queues, step), key=lambda o: (sum(users[t] for t in held(o)), o)
    )
    for t in held(offset):
        users[t] += 1
    return offset, held(offset)


def _give_back_sdma_queue_offset(device_index: int, held) -> None:
    users = _ASYNCLL_QUEUE_OFFSET_USERS[device_index]
    for t in held:
        users[t] -= 1
        if users[t] <= 0:
            del users[t]


def _hsa_cu_mask_cus(device_index: int, mp_count: int):
    """CUs HSA_CU_MASK leaves this process on `device_index`, or None if unrestricted.

    ROCr's syntax is `<gpus>:<cus>[;<gpus>:<cus>...]`, each side a comma list of
    decimal indices or `a-b` ranges, e.g. `0-7:0-63`. GPU indices are ROCr's
    enumeration order, which is the HIP/torch order unless HIP_VISIBLE_DEVICES
    reorders devices. A setting this cannot read returns None, so the ceiling
    falls back to the whole device rather than failing the op.
    """
    raw = os.environ.get("HSA_CU_MASK", "").strip()
    if not raw:
        return None

    def indices(text):
        out = set()
        for part in text.split(","):
            part = part.strip()
            if not part:
                continue
            lo, sep, hi = part.partition("-")
            lo, hi = int(lo), int(hi) if sep else int(lo)
            if lo < 0 or hi < lo:
                raise ValueError(part)
            out.update(range(lo, hi + 1))
        return out

    try:
        for entry in raw.split(";"):
            if not entry.strip():
                continue
            gpus, _, cus = entry.partition(":")
            if device_index in indices(gpus):
                found = indices(cus)
                if mp_count > 0:
                    found = {c for c in found if c < mp_count}
                return len(found)
    except ValueError:
        return None
    return None


def _asyncll_sdma_queues(model, gpu_per_node: int) -> int:
    """How many SDMA queues per pair to ask cco for (at least 1).

    `model` is detect_model()'s answer, None when the part is not one it knows.

    An explicit MORI_SDMA_NUM_CHANNELS is the operator saying what this machine
    can take, so it wins. It is read here, clamped to 1..8 as anvil does: cco
    creates queues only for an explicit count, so a 0 here would mean none.
    Without that deference this request silently beat the env knob, and the
    only way out of the MI308X abort was to edit the source.
    """
    try:
        env = int(os.environ.get("MORI_SDMA_NUM_CHANNELS", "0"))
    except ValueError:
        env = 0
    if env >= 1:
        return min(env, 8)
    want = min(8, max(1, gpu_per_node))
    cap = _ASYNCLL_SDMA_QUEUE_CAP.get(model)
    return min(want, cap) if cap else want


def _v2sdma_sdma_queues(model, own_queue: bool, requested=None) -> int:
    """SDMA queues per peer for v2_sdma: cfg.v2_sdma_queue_count, else
    MORI_SDMA_NUM_CHANNELS (clamped to 1..8), else the pair q, q ^ 1, two pairs
    with v2_sdma_own_queue (one each for two such ops), under the model's cap.
    Idle queues still cost: each KFD sdma_<gpu_id> read scans them."""
    if requested is not None:
        return requested
    try:
        env = int(os.environ.get("MORI_SDMA_NUM_CHANNELS", "0"))
    except ValueError:
        env = 0
    if env >= 1:
        return min(env, 8)
    want = 4 if own_queue else 2
    cap = _ASYNCLL_SDMA_QUEUE_CAP.get(model)
    return min(want, cap) if cap else want


def _env_enabled(name: str) -> bool:
    """A MORI boolean as C++ env::IsEnvVarEnabled reads it: unset or empty is off,
    0/false/off/no (any case) is off, anything else is on."""
    value = os.environ.get(name, "")
    return value != "" and value.lower() not in ("0", "false", "off", "no")


def _raw_stream(device_index: int) -> int:
    """The current stream on `device_index`, as a raw pointer.

    `torch.cuda.current_stream().cuda_stream` builds a Python Stream wrapper on
    every call -- ~14us a launch in the host profile, on a path where the host
    already paces the GPU. The private entry returns the pointer directly; it is
    what torch.compile's generated code uses. Fall back if it is ever renamed.

    The device index is passed in rather than queried: `torch.cuda.current_device()`
    is a lazy-init check plus a C call (~1.5us a launch in the same profile) for a
    value the op fixes at construction. The STREAM still has to be read every call
    -- a caller may run us under a different one.
    """
    try:
        return torch._C._cuda_getCurrentRawStream(device_index)
    except AttributeError:
        return torch.cuda.current_stream().cuda_stream


def scale_stride_bytes(scale_bytes: int) -> int:
    """What a DESTINATION scale row is laid down at (EpScaleStride in ep_cfg.hpp).

    Anything addressing the region itself strides by this; recv_scales() hides it.
    For callers sizing without a plan: the plan's own info["scaleStride"], asked
    of describe().
    """
    if scale_bytes <= 0:
        return 0
    return _dispatch_info(scale_bytes=int(scale_bytes))["scaleStride"]


def ep_staging_bytes(
    world_size: int,
    max_recv: int,
    scale_bytes: int,
    max_tok_per_rank: int = 0,
    topk: int = 8,
) -> int:
    """Bytes of the dispatch staging buffer (EpStagingTotalBytes in ep_cfg.hpp): the
    plan's info["stagingBytes"], asked of describe(). 0 where the dispatch does not
    stage (anything but gfx125x).

    ``max_recv`` is EpCfg.maxRecv, where 0 is not a cap of zero but "ask
    EpMaxRecv", which answers world_size * max_tok_per_rank -- and that is the
    Plan default, so a caller sizing the buffer straight from a Cfg hits it.
    Pass ``max_tok_per_rank`` with it; the kernel indexes staging at the cap it
    resolved, so a buffer sized at 0 is not a short allocation that faults but a
    write past the end of whatever the caller handed us. Past topk 16 a staged row
    is wider, so pass ``topk`` too.
    """
    recv = max_recv if max_recv > 0 else world_size * max_tok_per_rank
    if recv <= 0:
        raise ValueError(
            "ep_staging_bytes: max_recv is 0 (EpCfg's 'use EpMaxRecv' spelling) and "
            "no max_tok_per_rank was given, so the receive cap is unknown. Pass "
            "max_tok_per_rank, or pass an already-resolved cap as max_recv."
        )
    return _dispatch_info(
        world_size=int(world_size),
        max_recv=int(recv),
        max_tok_per_rank=int(max_tok_per_rank or recv // world_size),
        scale_bytes=int(scale_bytes),
        num_expert_per_token=int(topk),
    )["stagingBytes"]


@functools.lru_cache(maxsize=None)
def _dispatch_info_cached(fields: tuple) -> dict:
    return cb.EpDispatchPlan.describe(**dict(fields))


def _dispatch_info(**fields) -> dict:
    return _dispatch_info_cached(tuple(sorted(fields.items())))


@functools.lru_cache(maxsize=None)
def _combine_info_cached(fields: tuple) -> dict:
    return cb.EpCombinePlan.describe(**dict(fields))


# Must match EpXdbFlagSlots in include/mori/ops/dispatch_combine_v2/ep_cfg.hpp.
_XDB_FLAG_SLOTS = 256

PUSH_QGROUP = {
    "fp4_blockwise_1x32": 32,
    "fp4_blockwise_1x128": 128,
    "fp8_blockwise_1x32": 32,
}
# The combine request fields each push quant type turns on.
_PUSH_REQUEST = {
    "fp4_blockwise_1x32": (("combine_fp4", 1),),
    "fp4_blockwise_1x128": (("combine_fp4", 1), ("combine_fp4_f32_scale", 1)),
    "fp8_blockwise_1x32": (("combine_fp8", 1),),
}


def _push_quant(name):
    """The explicit push quant type `name` means; the push combine is gfx125x."""
    return resolve_quant_type(name, gfx125x=True)


def push_wire_nbytes(cfg) -> int:
    """Bytes of one landed row of the push combine (EpCombinePushWireBytes): the
    plan's info["pushWireBytes"], asked of describe(). Reads cfg.hidden_dim and
    cfg.quant_type; the push combine, and so this, is gfx125x only."""
    fields = (
        ("hidden_dim", int(cfg.hidden_dim)),
        *_PUSH_REQUEST[_push_quant(cfg.quant_type)],
    )
    return _combine_info_cached(tuple(sorted(fields)))["pushWireBytes"]


def push_land_rows(cfg) -> int:
    """Landing rows of the push combine, one per token and destination rank
    (EpCombinePushLandRows): the plan's info["pushLandRows"], asked of describe().
    Reads cfg.max_num_inp_token_per_rank, cfg.world_size and
    cfg.num_experts_per_token; gfx125x only, as the push combine is."""
    fields = (
        ("world_size", int(cfg.world_size)),
        ("max_tok_per_rank", int(cfg.max_num_inp_token_per_rank)),
        ("num_expert_per_token", int(cfg.num_experts_per_token)),
        *_PUSH_REQUEST["fp4_blockwise_1x32"],
    )
    return _combine_info_cached(tuple(sorted(fields)))["pushLandRows"]


_CARD_COMBINE_ROWS_MAX = 2048


_CARD_QUANT_TYPES = ("fp8_blockwise_1x32", "fp4_blockwise_1x32")
# The gfx942/gfx950 scatter combine's wires (combine_scatter_q_group); e2m1 needs gfx950.
_SCATTER_QUANT_TYPES = ("fp8_blockwise_1x32", "fp8_blockwise_1x128")
_SCATTER_FP4_QUANT_TYPES = ("fp4_blockwise_1x32", "fp4_blockwise_1x128")
# The AsyncLL combine's fp8 wires: elements per scale (EpInterNodeKernelCfg.combineQGroup).
_ASYNCLL_QUANT_GROUPS = {"fp8_blockwise_1x32": 32, "fp8_blockwise_1x128": 128}
_V2SDMA_MAX_ROWS = 65534  # rows + 1 fits the count trigger's 16 bits
_V2SDMA_COMBINES = ("pair", "stream", "auto")  # MORI_V2_SDMA_COMBINE
# MORI_V2_SDMA_RECV_BLOCKS unset: the fewest blocks that keep the receive's time.
_V2SDMA_RECV_SCHEDULE = ((8, 8), (16, 16), (32, 32), (64, 64), (0, 0))


class _V2SdmaRules(NamedTuple):
    """v2_sdma's round-hint thresholds: both ends of every link pick their kernels
    from them, so every rank must have the same."""

    dual_min: int  # gfx950: the dispatch on two queues per peer from this hint
    stream_min: int  # MORI_V2_SDMA_COMBINE=auto: the streamed combine from this hint
    small_max: int  # the small dispatch up to this hint; 0: none


# Reply bytes per link per round from which the streamed combine wins at 8 ranks
# (gfx942: one engine per link); fewer peers get more bandwidth: sqrt(7 / peers).
_V2SDMA_STREAM_LINK_BYTES = {"gfx942": 9.0e6, "gfx950": 13.0e6}


def _v2sdma_stream_min(cfg, arch) -> int:
    """The hint from which the streamed combine wins: a token sends a peer its
    reply when one of its top-k experts is there."""
    epr, experts = cfg.num_experts_per_rank, cfg.world_size * cfg.num_experts_per_rank
    miss = 1.0
    for i in range(cfg.num_experts_per_token):
        if experts - epr - i <= 0:
            miss = 0.0
            break
        miss *= (experts - epr - i) / (experts - i)
    link = (1 - miss) * cfg.hidden_dim * cfg.combine_elem_size
    if link <= 0:
        return 0  # no replies: either combine
    peers = max(cfg.world_size - 1, 1)
    per_link = _V2SDMA_STREAM_LINK_BYTES.get(arch, _V2SDMA_STREAM_LINK_BYTES["gfx950"])
    return math.ceil(per_link * math.sqrt(7 / peers) / link)


# Each threshold's env override, else its rule(cfg, arch).
_V2SDMA_RULES = {
    "dual_min": ("MORI_V2_SDMA_DUAL_MIN", lambda cfg, arch: 1536),
    "stream_min": ("MORI_V2_SDMA_STREAM_MIN", _v2sdma_stream_min),
    "small_max": ("MORI_V2_SDMA_SMALL_MAX", lambda cfg, arch: 16),
}
# Queue-count macros the op owns (the dispatch's per plan; CDUAL: the combine uses
# one queue): MORI_JIT_EXTRA_FLAGS may not set them.
_V2SDMA_HOST_MACRO_RE = re.compile(
    r"(?:^|\s)(?:-[DU]|--(?:un)?define-macro=?)\s*"
    r"(MORI_V2SDMA_(?:DUAL|FIELDQ|DUAL_MIN|FIELDQ_MIN|CDUAL|CDUAL_MIN))(?=[=\s]|$)"
)


def _card_layout(cfg):
    if (
        cfg.is_internode
        or cfg.async_ll
        or cfg.combine_dtype is not torch.bfloat16
        or not cfg.schedule
    ):
        return None
    shape = (cfg.world_size, cfg.hidden_dim, cfg.num_experts_per_token)
    epr = cfg.num_experts_per_rank
    rows = cfg.effective_max_recv
    if cfg.quant_type == "none":
        if (
            cfg.dispatch_dtype is not torch.bfloat16
            or os.environ.get("MORI_EP_BF16_PUSH", "1") == "0"
        ):
            return None
        push = tuning.bf16_push(*shape, experts_per_rank=epr)
        if push is None or any(
            b and -(-rows // b) > _CARD_COMBINE_ROWS_MAX for _, b, _ in push
        ):
            return None
    elif cfg.quant_type in _CARD_QUANT_TYPES:
        if not (
            cfg.dispatch_dtype is torch.bfloat16
            or cfg.dispatch_dtype in _FP8_TUNING_DTYPES
            or cfg.is_fp4
        ) or any(
            cw != 16 or -(-rows // cb) > _CARD_COMBINE_ROWS_MAX
            for _, _, _, cb, cw in cfg.schedule
        ):
            return None
    else:
        return None
    return tuning.card(*shape, experts_per_rank=epr)


def ll128_layout(cfg):
    if cfg.is_internode or cfg.async_ll:
        return None
    if cfg.quant_type == "none" and cfg.combine_dtype is not torch.bfloat16:
        return None
    if cfg.is_fp4:
        dt = "fp4"
    elif cfg.dispatch_dtype in _FP8_TUNING_DTYPES:
        dt = "fp8"
    elif cfg.dispatch_dtype is torch.bfloat16:
        dt = "bf16"
    else:
        return None
    from .hip_tuning_configs import ll128

    geom = ll128(
        cfg.world_size,
        cfg.hidden_dim,
        cfg.num_experts_per_token,
        dt,
        cfg.max_num_inp_token_per_rank,
        experts_per_rank=cfg.num_experts_per_rank,
        quant_type=cfg.quant_type,
    )
    if geom is None:
        return None
    cap = cfg.max_num_inp_token_per_rank
    n = geom.get("max_tok", cap)
    return dict(geom, max_tok=n, region_names=_LL_REGIONS if n < cap else _REGIONS)


class TokOffExt:
    peers = None

    @staticmethod
    def wanted(world=1) -> bool:
        return False

    def __init__(self, rank=0, world=1, dev=None):
        pass

    def zero(self):
        pass

    def close(self):
        pass


def _rdma_atomics_disabled():
    """MORI_EP_DISABLE_RDMA_ATOMICS as the C++ IsEnvVarEnabled reads it: set, and
    not 0/false/off/no."""
    value = os.environ.get("MORI_EP_DISABLE_RDMA_ATOMICS", "")
    return value.lower() not in ("", "0", "false", "off", "no")


def _relaxed_ordering_enabled():
    """MORI_IB_ENABLE_RELAXED_ORDERING as rdma.cpp reads it: exactly the value 1."""
    try:
        return int(os.environ.get("MORI_IB_ENABLE_RELAXED_ORDERING", "")) == 1
    except ValueError:
        return False


class EpDispatchCombineOpHip(EpDispatchCombineOp, backend="hip"):
    """C++/JIT-kernel EP op: gather combine, the quantized combine, and on
    gfx942/gfx950 the unquantized scatter combine, the recv cap, routing replay,
    local_expert_count and StdMoE.

    Dispatch transports bf16/fp32/fp8/fp4, combine reduces in bf16/fp32, and the
    two need not match -- an fp8-in/bf16-out op is just two plans with different
    dtypes. mori does no quantizing here: fp8/fp4 payloads arrive already packed.
    """

    # cfg.v2_sdma (set in __init__; False for an op built another way).
    _v2sdma = False

    def __init__(self, cfg, comm):
        from mori.ops.dispatch_combine import ep_sim_active

        if ep_sim_active():
            raise NotImplementedError(
                "MORI_EP_SIM_ENABLE simulates the flydsl backend of dispatch_combine_v2 only"
            )
        self.cfg = cfg
        self.comm = comm
        self._device_index = torch.cuda.current_device()
        dev = torch.device("cuda", self._device_index)
        self.dev = dev
        self._recv_cap = cfg.effective_max_recv
        self._closed = False
        # Arena views, built once. Every one below is a pure function of cfg and
        # of an arena pointer that never moves, yet dispatch() rebuilt five of
        # them per call -- torch.as_tensor + view showed up in the host profile at
        # ~27us a round, on a path where the host already paces the GPU.
        self._views = {}
        # This round's segmented stride, 0 for the compact layout (see
        # _set_segment_stride). Combine and the views follow the last dispatch.
        self._seg_stride = 0
        # gfx125x routes to the TDM kernel, which needs a superset arena (plan A).
        _arch = getattr(torch.cuda.get_device_properties(dev), "gcnArchName", "") or ""
        self._arch = _arch.split(":")[0]
        self._is1250 = is_gfx125x_arch(_arch)
        self._v2sdma = bool(getattr(cfg, "v2_sdma", False))
        self._multi_processor_count = torch.cuda.get_device_properties(
            dev
        ).multi_processor_count
        # Compiled into the v2 / v2_ll plans (kConfig.noRdmaAtomics).
        self._no_rdma_atomics = _rdma_atomics_disabled()
        # Whether cco allocated its windows uncached, so a combine relay's staging stores bypass
        # L2 (kConfig.windowUncached); the kernel also requires gfx942/gfx950 for that.
        from mori.cco import cco as _cco

        self._window_uncached = _cco.window_uncached()
        lay = (
            ll128_layout(cfg) if self._is1250 and cfg.low_latency is not False else None
        )
        split = lay is not None and lay["max_tok"] < cfg.max_num_inp_token_per_rank
        self._ll128_geom = None if split else lay
        self._ll128_split = lay if split else None
        self._ll_recv_cap = cfg.world_size * lay["max_tok"] if split else 0
        self._ll_last = False
        card = _card_layout(cfg) if self._is1250 else None
        self._ll128_dedup = card is not None and card.get("ll_dedup", True)
        self._card = card if self._ll128_geom is None else None

        # "auto" resolves before the gate and the arena, from the config alone,
        # so every rank reaches the same answer; the regions depend on it.
        if cfg.async_ll_recv_layout == "auto":
            supported = not self._asyncll_segmented_unsupported(cfg)
            cfg = dataclasses.replace(
                cfg, async_ll_recv_layout="segmented" if supported else "compact"
            )
            self.cfg = cfg

        # Gate FIRST: rejecting a config after taking a symmetric window would
        # leak it (the arena is registered with the communicator), and the whole
        # point of the gate is that an unsupported config never gets that far.
        self._gate(
            KernelSet(dispatch={}, combine={}, unsupported=self._unsupported(cfg))
        )
        if lay is None and not cfg.is_internode and not cfg.async_ll:
            self._warn_unused_low_latency()
        # Active QP counts set_active_qps() may switch to. Each is compiled for
        # every bucket geometry, so a switch never compiles at launch.
        self._selectable_active_qps = tuple(cfg.active_qp_counts or ())
        self._active_qps_override = None

        if self._ll128_geom is not None and cfg.schedule:
            comb_b, comb_w = self._ll128_geom["combine"]
            if "dispatch" in self._ll128_geom:
                disp_b, disp_w = self._ll128_geom["dispatch"]
                cfg.schedule = ((None, disp_b, disp_w, comb_b, comb_w),)
            else:
                cfg.schedule = tuple(
                    (e, db, dw, comb_b, comb_w) for (e, db, dw, _, _) in cfg.schedule
                )
        self._schedule = tuning.resolve_schedule(
            cfg, cu_count=self._multi_processor_count
        )
        self._ll_schedule = tuning.resolve_ll_schedule(
            cfg, cu_count=self._multi_processor_count
        )
        rows = self._schedule + self._ll_schedule
        if (
            cfg.rank == 0
            and not cfg.async_ll
            and not self._v2sdma
            and logger.isEnabledFor(logging.INFO)
        ):
            logger.info("%s", tuning.describe_schedule(cfg, rows))
        self._dispatch_specs = tuple(dict.fromkeys(row.dispatch for row in rows))
        self._combine_specs = tuple(dict.fromkeys(row.combine for row in rows))
        if self._card is not None and any(
            spec.warp_per_block <= 8
            or spec.warp_per_block < cfg.world_size
            or spec.block_num + self._card["pull_blocks"] > self._multi_processor_count
            or (
                cfg.is_fp4
                and (cfg.world_size <= 4 or spec.warp_per_block == cfg.world_size)
            )
            for spec in self._dispatch_specs
        ):
            self._card = None
        self._bf16_push = self._bf16_push_layout(cfg)
        self._card_quant = (
            self._card is not None and cfg.quant_type in _CARD_QUANT_TYPES
        )
        if self._bf16_push is None and not self._card_quant:
            self._card = None
        self._push_specs = tuple(
            dict.fromkeys(
                tuning.KernelConfig("intra", b, w) for _, b, w in self._bf16_push or ()
            )
        )
        # What each intranode plan will report, per variant -- its arena regions,
        # staging, push landing -- asked before any of them is built.
        self._disp_infos, self._comb_infos = self._describe(cfg)
        if cfg.async_ll:
            # Resolved once, before the arena: it is sized from the direct flag, and
            # every AsyncLL kernel renders the same two values (_asyncll_request).
            # The second value (MORI_ASYNCLL_SKIP_RESET) selects nothing; it is
            # parsed only so existing settings validate.
            self._asyncll_mode, _ = self._asyncll_options(cfg, self._arch)
            self._asyncll_reserve_on = self._asyncll_reserve(
                self._asyncll_mode, cfg, self._arch
            )
            # Resolved even when reserve decides it, so a bad value still raises.
            direct = self._asyncll_direct(self._asyncll_mode, cfg, self._arch)
            self._asyncll_direct_on = self._asyncll_reserve_on or direct
            if self._asyncll_direct_on and not self._arch.startswith(
                ("gfx942", "gfx950")
            ):
                raise ValueError(
                    f"MORI_ASYNCLL_DIRECT=1 is supported on gfx942/gfx950, not {self._arch}"
                )
        self.arena = SymmArena(comm, self._regions(cfg))
        try:
            self._build(cfg, comm)
        except BaseException:
            # Everything past SymmArena() takes device resources the interpreter
            # does not own (a symmetric window, QPs, JIT plans); a partial
            # __init__ leaves no object for close() to run on, so unwind here.
            self._close_backend()
            self.arena.close()
            raise
        # _build zeroes this rank's arena, and a peer's first call already writes
        # into it (its signal lands in this rank's recv-count slot). A zero that runs
        # after that write wipes it, and this rank's first dispatch then waits forever
        # for the signal. Every rank finishes its zeroes before any rank can make a
        # call.
        torch.cuda.synchronize(dev)
        comm.barrier()

    def _bf16_push_layout(self, cfg):
        if (
            not self._is1250
            or cfg.is_internode
            or cfg.async_ll
            or cfg.quant_type != "none"
            or (
                cfg.dispatch_dtype is not torch.bfloat16
                and cfg.dispatch_dtype not in _FP8_TUNING_DTYPES
            )
            or cfg.combine_dtype is not torch.bfloat16
            or not cfg.schedule
            or self._ll128_geom is not None
        ):
            return None
        flag = os.environ.get("MORI_EP_BF16_PUSH", "1")
        if flag not in ("0", "1"):
            raise ValueError(f"MORI_EP_BF16_PUSH must be '0' or '1', got {flag!r}")
        if flag == "0":
            return None
        lay = tuning.bf16_push(
            cfg.world_size,
            cfg.hidden_dim,
            cfg.num_experts_per_token,
            experts_per_rank=cfg.num_experts_per_rank,
        )
        if lay is not None and self._card is not None:
            lay = tuple((mx, b, 16) for mx, b, _ in lay)
        return lay

    def _push_card(self):
        return {} if self._card is None else dict(card_combine=True)

    def _build(self, cfg, comm):
        dev = self.dev
        self.arena.zero()

        if self._v2sdma:
            self._make_traffic_stats(cfg, comm, "v2_sdma")
            self._dev_comm = self._v2sdma_dev_comm(cfg, comm)
            self._v2sdma_take_queue_offset(cfg)
            self._kernels = self._build_kernels(cfg, self.arena)
            self._v2sdma_alloc_buffers(cfg)
            return

        # The internode passes need a device communicator, and it has to exist
        # before the kernels are bound: the plans take it by value.
        # AsyncLL needs one on a single node too -- ccoSdma hangs off the device
        # communicator, not off the window -- which is why the test is not just
        # is_internode.
        self._dev_comm = (
            self._make_dev_comm(cfg, comm)
            if (cfg.is_internode or cfg.async_ll)
            else None
        )
        # SDMA queue offset (QueueForPe adds it to the destination PE): 0, the
        # shared queue, unless the caller opted in. LSA uses no SDMA queue.
        self._sdma_queue_offset = 0
        self._holds_sdma_queue_offset = False
        if (
            cfg.async_ll
            and cfg.async_ll_transport == "sdma"
            and cfg.async_ll_own_sdma_queue
            and self._dev_comm is not None
            and self._dev_comm.sdma_num_queue > 1
        ):
            self._sdma_queue_offset, self._sdma_queue_held = _take_sdma_queue_offset(
                self._device_index, self._dev_comm.sdma_num_queue
            )
            self._holds_sdma_queue_offset = True

        # gfx1250 dispatch staging: one dynamically-allocated buffer shared by
        # all dispatch schedule variants.  Must be set before _build_kernels
        # because dispatch plans bind the pointer at construction time.
        self.dispatch_staging = None
        stg_bytes = max((i["stagingBytes"] for i in self._disp_infos), default=0)
        if stg_bytes > 0:
            self.dispatch_staging = torch.zeros(
                stg_bytes, dtype=torch.uint8, device=dev
            )

        # Before the kernels: the plans are bound to its address. The gfx125x intranode bodies
        # do not count, so they get no block.
        self._traffic_stats = None
        if cfg.async_ll:
            self._make_traffic_stats(cfg, comm, "async_ll")
        elif cfg.is_internode:
            self._make_traffic_stats(cfg, comm, "internode")
        elif not self._is1250:
            self._make_traffic_stats(cfg, comm, "intranode")
        else:
            note_uncounted("EP v2 on one node on gfx125x", cfg.rank)
        self._kernels = self._build_kernels(cfg, self.arena)

        if cfg.is_internode or cfg.async_ll:
            self._alloc_internode_buffers(cfg)
            return

        topk = cfg.num_experts_per_token
        max_tok = cfg.max_num_inp_token_per_rank
        i32 = dict(dtype=torch.int32, device=dev)
        self.token_dest_map = torch.zeros(max_tok * topk, **i32)
        self._null_flat = cfg.world_size * cfg.effective_max_recv
        self.routing_dest_map = torch.full_like(self.token_dest_map, self._null_flat)
        # The send counts, then per destination its reservation base and, from the
        # dispatch signal on, the push combine's landing offset of the rows it
        # returns (EpFp4LandTo; dispatch writes it, combine reads it).
        self.dest_pe_counter = torch.zeros(2 * cfg.world_size, **i32)
        self.total_recv = torch.zeros(1, **i32)
        self._recv = self.total_recv
        self._ll_recv = torch.zeros(1, **i32) if self._ll128_split is not None else None
        self._snapshot_zeroes_count = self._ll128_split is not None or (
            self._ll128_geom is not None and "dispatch" in self._ll128_geom
        )
        self.dispatch_barrier = torch.zeros(1, dtype=torch.uint32, device=dev)
        self.combine_barrier = torch.zeros(1, dtype=torch.uint32, device=dev)
        # Monotone epoch. Starts at 1 so the zeroed barrier slots cannot alias
        # the first launch's flag value. The gfx1250 combine barrier gives every
        # block a private slot (EpXdbFlagSlots in ep_cfg.hpp), so it is the only
        # writer of its own epoch; the portable path only ever uses slot 0.
        self.cross_device_flag = torch.ones(
            _XDB_FLAG_SLOTS if self._is1250 else 1, dtype=torch.int64, device=dev
        )
        self.combine_out = torch.zeros(
            max_tok * cfg.hidden_dim, dtype=cfg.combine_dtype, device=dev
        )
        self.combine_out_weights = torch.zeros(
            max_tok * topk, dtype=torch.float32, device=dev
        )
        # gfx1250 combine's intra-grid barrier fan-out (local scratch, 16 lines/block);
        # size to the largest combine block_num any variant launches. Portable path
        # never touches it -> left None (binds as 0).
        self.combine_barrier_fan = None
        if self._is1250:
            max_comb_blocks = max(
                spec.block_num for spec in (*self._combine_specs, *self._push_specs)
            )
            if max_comb_blocks > _XDB_FLAG_SLOTS:
                raise ValueError(
                    f"combine block_num {max_comb_blocks} exceeds the {_XDB_FLAG_SLOTS} "
                    "per-block xdb epoch slots the entry barrier owns"
                )
            self.combine_barrier_fan = torch.zeros(max_comb_blocks * 16, **i32)

    # -- internode -------------------------------------------------------
    #
    # Multi-node configs run a sequence of passes (2 for dispatch, 2-3 for
    # combine) over the internode arena (16 regions, 17 with scales) with a
    # device communicator, instead
    # of two kernels over nine regions. Everything else -- the arena, the plan
    # API, the library -- is the same, which is why this lives here rather than
    # in a backend of its own.

    @staticmethod
    def _make_dev_comm(cfg, comm):
        """The communicator the internode kernels take by value.

        Two requirements the defaults do not meet, made here so no caller has to
        know them:

        * RAIL rather than the CROSSNODE default. The kernels talk only to their
          own local rank on other nodes, so that is the only connection set they
          need, and asking for more costs QPs that never carry traffic.
        * num_qp_per_pe allocated contexts. Each kernel sends on a prefix of
          them (its active count, KernelConfig.active_qps); the count stored in
          the DevComm stays the allocation because it is also the endpoint-array
          stride for world-rank addressing.
        """
        from mori.cco import cco as _cco
        from mori.cco.communicator import DevCommHandle

        requirements = _cco.DevCommRequirements()
        requirements.gda_connection_type = _cco.GDA_CONNECTION_RAIL
        requirements.gda_context_count = max(1, cfg.num_qp_per_pe)
        if cfg.async_ll and cfg.nodes > 1:
            # CROSSNODE, not the RAIL set the v2/v2_ll families ask for. Those
            # aggregate through a same-rail proxy -- each rank only ever talks to
            # its own local rank on another node -- so same-rail QPs are all they
            # can use. AsyncLL addresses peers individually: rank i sends to rank
            # j directly, which is a cross-rail path and needs a QP to every
            # cross-node peer.
            #
            # This also means AsyncLL cannot run across nodes on a rail-only
            # fabric. That failure is silent (QP setup is a TCP exchange and
            # succeeds; no data moves), so confirm the fabric with an ib_write_bw
            # between two DIFFERENT rails before trusting a multi-node run.
            requirements.gda_connection_type = _cco.GDA_CONNECTION_CROSSNODE
        if cfg.async_ll and cfg.async_ll_transport == "sdma":
            # One SDMA queue per peer. The transfer kernels run one issuing warp
            # per destination and the queue is picked as (destPe + the op's
            # sdmaQueueOffset) % sdmaNumQueue, so fewer queues than peers folds
            # two warps onto one queue -- correct, but they then serialise on its
            # in-order commit chain. Eight is the hardware cap; above it cco
            # clamps with a warning.
            #
            # The count is a PERFORMANCE knob, not a correctness one, and asking
            # for more than a pair can hold is fatal rather than degrading:
            # anvil's queue creation is CHECK_HSAKMT_SUCCESS, which exit()s. On
            # 8xMI308X, 8 queues per pair gets HSAKMT_STATUS_NO_MEMORY from
            # hsaKmtCreateQueueExt and every rank leaves the process -- its xGMI
            # engines fold to the even ids {2,4,6} and ROCr's own blit queues
            # take part of that, so three is what fits. With <= 3 the whole
            # AsyncLL suite passes there, which is why this clamps rather than
            # trying to recover: by the time the request is refused the process
            # is already gone.
            requirements.sdma_queue_count = _asyncll_sdma_queues(
                _gpu.detect_model(), cfg.gpu_per_node
            )
        handle = DevCommHandle(comm, requirements=requirements)

        # A rejected handle still owns its QPs, so every exit below its
        # construction has to release it.
        try:
            # The kernels address peers by world rank out of this communicator, so
            # a cfg.world_size that disagrees names ranks that do not exist.
            if handle.world_size != cfg.world_size:
                raise ValueError(
                    f"EP's world_size ({cfg.world_size}) != CCO's world_size "
                    f"({handle.world_size}): the kernels index peers by world rank "
                    "out of this communicator"
                )
            # EP derives "which ranks share a node" from cfg.gpu_per_node; CCO
            # derives its LSA team from the physical topology. Nothing forces the
            # two to agree, and the kernel resolves a same-node peer as
            # `worldPe - lsaBase`, which is only an LSA rank if they do. A mismatch
            # does not fault -- it reads the wrong rank's copy -- so it is checked
            # once, here, where both numbers are visible.
            if handle.lsa_size != cfg.gpu_per_node:
                raise ValueError(
                    f"EP's gpu_per_node ({cfg.gpu_per_node}) != CCO's lsa_size "
                    f"({handle.lsa_size}): EP's idea of a node and the flat-VA team "
                    "are different sets, so a peer-indexed access would resolve to "
                    "the wrong rank"
                )
            expected_lsa_rank = cfg.rank % cfg.gpu_per_node
            if handle.lsa_rank != expected_lsa_rank:
                raise ValueError(
                    f"rank {cfg.rank} has CCO lsa_rank {handle.lsa_rank} but EP's node "
                    f"layout implies {expected_lsa_rank}: world ranks are not laid out "
                    "node-major, so worldPe - lsaBase is not an LSA rank"
                )
            # The env check in _asyncll_unsupported catches MORI_ENABLE_SDMA being
            # unset before anything is built, but it is not the only way to end
            # up with no queues: a library built BUILD_CCO_SDMA=OFF, or peers that
            # do not report SDMA capability, get 0 too. cco only logs that, and
            # every ccoSdma put then moves no bytes, so the receiver spins on a
            # count that never arrives -- a hang, not an error. Ask the handle for
            # what it actually connected. A node of one has no same-node peer and
            # makes no SDMA put at all, so 0 is correct there.
            if (
                cfg.async_ll
                and cfg.async_ll_transport == "sdma"
                and handle.lsa_size > 1
                and handle.sdma_num_queue == 0
            ):
                raise ValueError(
                    "async_ll_transport='sdma' but this communicator has no SDMA "
                    "queues (mori built with BUILD_CCO_SDMA=OFF, MORI_ENABLE_SDMA "
                    "unset, or a rank has no queue for an LSA peer -- the log above "
                    "says which); every transfer would be a no-op and the receiver "
                    "would wait forever. Use async_ll_transport='lsa', which needs "
                    "no engine, or fix the SDMA setup"
                )
        except BaseException:
            handle.close()
            raise
        return handle

    def _alloc_internode_buffers(self, cfg):
        """The local (non-symmetric) buffers the internode passes write.

        Sizes transcribed from EpDispatchCombineHandle's hipMallocs for the same
        config; the kernel indexes them with arithmetic derived from the same
        numbers, so a formula that is merely close overruns silently.
        """
        dev = self.dev
        i32 = dict(dtype=torch.int32, device=dev)
        world_size, gpu_per_node = cfg.world_size, cfg.gpu_per_node
        n_nodes = cfg.nodes
        max_tokens_per_rank = cfg.max_num_inp_token_per_rank
        topk = cfg.num_experts_per_token

        self.lsa_base = (cfg.rank // gpu_per_node) * gpu_per_node

        # The base hands one of these to every dispatch as `dest_map` -- which one
        # depends on whether the caller asked for a routing handle -- and it is
        # what the kernel reads as dispDestTokIdMap. Sized the way v1 sizes that
        # buffer: the kernel indexes it by (token, expert), but v1 allocates the
        # worst case and the region test does not cover it, so this stays
        # conservative rather than clever.
        # Direct AsyncLL: only tok * topk + j with tok < max_tokens_per_rank is read.
        map_entries = (
            max_tokens_per_rank * topk
            if cfg.async_ll and self._asyncll_direct_on
            else world_size * max_tokens_per_rank * cfg.num_experts_per_rank
        )
        self.token_dest_map = torch.zeros(map_entries, **i32)
        self._null_flat = world_size * cfg.effective_max_recv
        self.routing_dest_map = torch.full_like(self.token_dest_map, self._null_flat)

        self.inter_disp_dest_tok_id_map = torch.zeros(
            n_nodes * max_tokens_per_rank * topk, **i32
        )
        self.inter_disp_send_map = torch.zeros(n_nodes * max_tokens_per_rank, **i32)
        # Counts completions. NOT the local half of the symmetric chunk-flag
        # region despite the name: that one is written by dispatch and read+
        # cleared by combine, which enumerates its work from dispatch's leftovers.
        # The v2_ll combine counts one piece per QP of each chunk (one warp's tokens).
        self.inter_chunk_flag_combine = torch.zeros(
            n_nodes
            * max(
                max_tokens_per_rank * 2,
                -(-max_tokens_per_rank // CHUNK_TOKENS) * cfg.num_qp_per_pe,
            ),
            **i32,
        )
        self.dest_pe_counter = torch.zeros(world_size, **i32) if cfg.async_ll else None
        # Per node for the internode kernels; per peer for AsyncLL's shared send transfer.
        self.block_flag_counter = torch.zeros(max(n_nodes, world_size), **i32)
        # AsyncLL only: recv slot -> the send-buffer slot it arrived in, written by
        # dispatch's RecvCopy and read by combine's SendCopy. One entry per slot
        # this rank can receive into.
        self.disp_receiver_idx_map = (
            torch.zeros(cfg.effective_max_recv, **i32) if cfg.async_ll else None
        )
        self.total_recv = torch.zeros(1, **i32)
        self._recv, self._ll_recv = self.total_recv, None
        self.dispatch_barrier = torch.zeros(world_size, dtype=torch.uint32, device=dev)
        self.combine_barrier = torch.zeros(world_size, dtype=torch.uint32, device=dev)
        self.inter_blocks_barrier = torch.zeros(4, dtype=torch.uint32, device=dev)
        # Zero, not one: the internode kernels start their cross-device epoch at
        # 0 (v1 seeds it that way for exactly these kernel types).
        self.cross_device_flag = torch.zeros(1, dtype=torch.int64, device=dev)

        # Views onto the arena, NOT fresh tensors: EpCombineAll writes the
        # symmetric regions, so a local buffer here would be returned to the
        # caller unwritten. The base slices these to (ct, hidden) / (ct, topk)
        # and never learns which layout it is looking at.
        self.combine_out = from_gpu_ptr(
            self.arena.local_ptr("inter_combine_out"),
            (max_tokens_per_rank * cfg.hidden_dim,),
            cfg.combine_dtype,
        )
        # Absent from a direct AsyncLL arena; AsyncLL refuses the weight fold anyway.
        self.combine_out_weights = (
            from_gpu_ptr(
                self.arena.local_ptr("combine_out_weights"),
                (max_tokens_per_rank * topk,),
                torch.float32,
            )
            if self.arena.has("combine_out_weights")
            else None
        )

        # Pin everything fixed for the op's lifetime, now that every buffer it
        # names exists. The launch path re-fills every field passed through
        # `args` on every call -- only bound values reach the plan's cached
        # struct -- so passing the whole schema each time cost a ctypes field
        # write per field per launch. Binding leaves six.
        static_args = self._internode_static_args()
        for plan in self._plans:
            plan.bind(**static_args)

    def _internode_unsupported(self, cfg) -> tuple[str, ...]:
        bad = []
        # Checked HERE rather than where the plans are built: _build_internode_kernels
        # runs after the arena and the device communicator are taken, and its caller
        # does not gate on what it returns.
        for leg, leg_dtype in (
            ("dispatch", cfg.dispatch_dtype),
            ("combine", cfg.combine_dtype),
        ):
            if leg_dtype not in self._INTERNODE_DTYPE:
                bad.append(
                    f"{leg} dtype {leg_dtype} has no internode kernel "
                    f"(have {', '.join(self._INTERNODE_DTYPE.values())})"
                )
        if cfg.combine_dtype == torch.float4_e2m1fn_x2:
            bad.append("fp4 combine is not supported on the internode path")
        elif cfg.dispatch_dtype == torch.float4_e2m1fn_x2 and cfg.combine_dtype not in (
            torch.bfloat16,
            torch.float32,
        ):
            bad.append(
                "fp4 dispatch requires bf16 or fp32 combine on the internode path"
            )
        if cfg.is_scatter:
            bad.append("combine_mode='scatter' (the internode kernels gather)")
        if getattr(self, "_no_rdma_atomics", False) and _relaxed_ordering_enabled():
            bad.append(
                "MORI_EP_DISABLE_RDMA_ATOMICS with MORI_IB_ENABLE_RELAXED_ORDERING=1 "
                "(with relaxed ordering a WRITE signal may become visible before its data)"
            )
        if cfg.enable_std_moe:
            bad.append("enable_std_moe (not implemented on the internode path)")
        if cfg.quant_type != "none":
            bad.append(
                f"quant_type={cfg.quant_type!r} (the internode combine is unquantised)"
            )
        # The internode kernel lays the scale rows down PACKED, and recv_scales()
        # hands them back as an int32 view; a row that is not a whole number of
        # dwords has no such view, and rounding it up runs off the region.
        raw_scale_bytes = cfg.scale_dim * cfg.scale_type_size
        if raw_scale_bytes % 4:
            bad.append(
                f"per-token scale row of {raw_scale_bytes} B "
                f"(scale_dim={cfg.scale_dim} x {cfg.scale_type_size}); "
                "the row must be a whole number of dwords"
            )
        # The same-destination dedup is a ballot with one lane per expert.
        from .dispatch_combine_op import WAVE

        if cfg.num_experts_per_token >= WAVE:
            bad.append(
                f"num_experts_per_token ({cfg.num_experts_per_token}) must be "
                f"smaller than the {WAVE}-wide wavefront"
            )
        # EpCombineAll's per-warp shared pointer arrays are sized topk wide
        # (EpInterNodeCombineSharedBytes) but indexed 0..nNodes -- it clears and
        # fills one slot per node. With topk < nodes a warp writes into its
        # neighbour's slot and the last warp runs off the array, so the fold
        # silently reads the wrong sources. Reject instead of corrupting.
        if cfg.num_experts_per_token < cfg.nodes:
            bad.append(
                f"num_experts_per_token ({cfg.num_experts_per_token}) must be at "
                f"least the node count ({cfg.nodes}): the combine fold indexes "
                "its topk-wide shared pointer arrays by node"
            )
        return tuple(bad)

    # -- backend hooks -----------------------------------------------------

    @staticmethod
    def _scale_i32(cfg) -> int:
        """Dwords in the SOURCE scale row. _unsupported rejects a row that is not
        already dword-sized, so the rounding here never actually rounds."""
        return (cfg.scale_dim * cfg.scale_type_size + 3) // 4

    def scale_stride_bytes(self) -> int:
        """Padded to 128 B on the INTRANODE path; the base returns the row
        unchanged. The internode kernel lays its rows down packed
        (`destTokId * ScaleBytes`, ScaleBytes = scaleDim * scaleTypeSize) and
        internode_regions sizes out_scales that way, so there it is the row itself.
        Before there is an op, EpDispatchPlan.describe(...)["scaleStride"]."""
        # AsyncLL stages scales the same packed way the internode kernels do
        # (destTokId * ScaleBytes), so it reads the row unchanged too.
        if self.cfg.is_internode or self.cfg.async_ll or self._v2sdma:
            return self._scale_row_bytes()
        return self._disp_infos[0]["scaleStride"]

    def _dispatch_warps(self, cfg, spec):
        """The warp count a dispatch plan of this schedule row is built with. The
        dispatch's warps are its role split, so unless the caller pinned one the Cfg
        derives it from the payload (0 asks for that) instead of taking the table's.

        Pinned means the CALLER set it: _resolve_geometry has already filled the field
        from the tuning table by the time a backend sees the config, so the field being
        non-None says nothing. _pinned_geometry is the record of what was passed in."""
        if not self._is1250 and "warp_num_per_block" not in cfg._pinned_geometry:
            return 0
        return spec.warp_per_block

    def _describe(self, cfg):
        """(dispatch infos, combine infos): every intranode variant, asked of
        describe(), which compiles nothing. Empty on the internode and AsyncLL
        paths, whose regions come from their own formulas (v2_sdma too)."""
        if cfg.is_internode or cfg.async_ll or self._v2sdma:
            return (), ()
        disp, comb = self._plan_requests(cfg)
        return (
            tuple(
                cb.EpDispatchPlan.describe(
                    **self._variant_request(disp, blocks),
                    block_num=spec.block_num,
                    warp_per_block=self._dispatch_warps(cfg, spec),
                    call_tok_max=cap,
                )
                for spec in self._dispatch_specs
                for cap, blocks in self._dispatch_variants(cfg, spec)
            ),
            tuple(
                cb.EpCombinePlan.describe(
                    **comb,
                    block_num=spec.block_num,
                    warp_per_block=spec.warp_per_block,
                )
                for spec in self._combine_specs
            )
            + tuple(
                cb.EpCombinePlan.describe(
                    **comb,
                    **self._push_card(),
                    combine_bf16_push=True,
                    block_num=spec.block_num,
                    warp_per_block=spec.warp_per_block,
                )
                for spec in self._push_specs
            ),
        )

    def _snapshot_recv_views(self, disp_spec):
        if disp_spec == _LL_SPEC:
            names, cap = ("ll_recv_to_src_token", "ll_out_idx"), self._ll_recv_cap
        else:
            geom = self._ll128_geom
            if geom is None:
                return None
            if "dispatch" not in geom:
                raise ValueError(
                    "snapshot=True on an op whose LL128 combine runs behind the schedule's "
                    "dispatch: that combine reads the slot map peers write into the arena, "
                    "which the next dispatch overwrites"
                )
            names, cap = ("recv_to_src_token", "out_idx"), self._recv_cap
        return (
            from_gpu_ptr(self.arena.local_ptr(names[0]), (cap,), torch.int32),
            from_gpu_ptr(
                self.arena.local_ptr(names[1]),
                (cap * self.cfg.num_experts_per_token,),
                torch.int32,
            ),
        )

    def _reverse_source(self, disp_spec):
        if disp_spec != _LL_SPEC:
            return super()._reverse_source(disp_spec)
        view = self._views.get("ll_reverse")
        if view is None:
            view = self._views["ll_reverse"] = from_gpu_ptr(
                self.arena.local_ptr("ll_recv_to_src_token"),
                (self._ll_recv_cap,),
                torch.int32,
            )
        return view, self._ll_reencode

    def _ll_reencode(self, rev):
        n = self._ll128_split["max_tok"]
        return rev // n * self.cfg.max_num_inp_token_per_rank + rev % n

    def _regions(self, cfg):
        if self._v2sdma:
            return v2sdma_regions(cfg)
        if cfg.async_ll:
            # Same names, per-rank send extents. See asyncll_regions. The kernels are
            # checked against the direct flag this arena was sized with.
            self._arena_direct = self._asyncll_direct_on
            self._arena_reserve = self._asyncll_reserve_on
            return asyncll_regions(
                cfg, direct=self._arena_direct, reserve=self._arena_reserve
            )
        if cfg.is_internode:
            # Sized exactly, region by region. v1 sizes its arena with a 256 MB
            # slack term on a rough estimate; this is the exact sum, which is both
            # the point (an overrun fails instead of landing in the slack) and the
            # risk (a wrong formula corrupts a neighbour). test_internode_regions
            # compares every entry against what v1 allocates for the same config.
            return internode_regions(cfg)
        # Sized by the plans themselves (EpRegion* in ep_cfg.hpp), every variant
        # asked, so the arena covers each one.
        regions = cb.arena_regions(
            *self._disp_infos, *self._comb_infos, region_names=_REGIONS
        )
        ll = self._ll128_requests(cfg)
        if ll is not None:
            sizes = dict(regions)
            for name, n in cb.arena_regions(
                cb.EpDispatchPlan.describe(**ll[0]),
                cb.EpCombinePlan.describe(**ll[1]),
                region_names=self._ll128_split["region_names"],
            ):
                sizes[name] = max(sizes.get(name, 0), n)
            regions = list(sizes.items())
        if any(name == "out_scales" for name, _ in regions):
            # The kernel lays scale rows down at a 128 B pitch, which only lands
            # aligned if the region does; that is another file's constant.
            assert SymmArena._ALIGN % _SCALE_ALIGN == 0, (
                f"SymmArena._ALIGN={SymmArena._ALIGN} does not keep scale regions "
                f"{_SCALE_ALIGN} B-aligned; the padding in EpScaleStride buys nothing"
            )
        return regions

    @classmethod
    def _per_rank_vmm(cls, cfg, n_ops=1, arch=None):
        """EpDispatchCombineOp.per_rank_vmm for the formula-sized arenas (AsyncLL,
        internode, v2_sdma); the intranode arena comes from the compiled plans."""
        if getattr(cfg, "v2_sdma", False):
            return v2sdma_per_rank_vmm(cfg, n_ops)
        if not (cfg.async_ll or cfg.is_internode):
            return super()._per_rank_vmm(cfg, n_ops, arch)
        if arch is None:
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            arch = (getattr(props, "gcnArchName", "") or "").split(":")[0]
        if cfg.async_ll:
            # The same resolution as __init__: "auto" first, then mode and direct.
            if cfg.async_ll_recv_layout == "auto":
                probe = object.__new__(cls)
                probe._arch = arch
                supported = not probe._asyncll_segmented_unsupported(cfg)
                cfg = dataclasses.replace(
                    cfg, async_ll_recv_layout="segmented" if supported else "compact"
                )
            mode, _ = cls._asyncll_options(cfg, arch)
            reserve = cls._asyncll_reserve(mode, cfg, arch)
            direct = cls._asyncll_direct(mode, cfg, arch)
            regions = asyncll_regions(cfg, direct=reserve or direct, reserve=reserve)
        else:
            regions = internode_regions(cfg)
        return arena_per_rank_vmm(regions, n_ops)

    def _asyncll_unsupported(self, cfg) -> tuple[str, ...]:
        """AsyncLL's own range. Checked before the arena or the communicator is
        taken, like every other gate here."""
        bad = []
        # Shares the internode kernels' dtype and feature range -- it reduces the
        # same way and stages through the same slots -- except packed fp4, which
        # only the v2/v2_ll dispatch carries.
        dtypes = {k: v for k, v in self._INTERNODE_DTYPE.items() if v != "fp4"}
        for leg, leg_dtype in (
            ("dispatch", cfg.dispatch_dtype),
            ("combine", cfg.combine_dtype),
        ):
            if leg_dtype not in dtypes:
                bad.append(
                    f"{leg} dtype {leg_dtype} has no AsyncLL kernel "
                    f"(have {', '.join(dtypes.values())})"
                )
        if cfg.active_qp_counts:
            bad.append("active_qp_counts (AsyncLL has no set_active_qps)")
        if cfg.is_scatter:
            bad.append("combine_mode='scatter' (the AsyncLL combine gathers)")
        if cfg.enable_std_moe:
            bad.append("enable_std_moe (not implemented on the AsyncLL path)")
        if cfg.quant_type != "none":
            bad.extend(self._asyncll_quant_unsupported(cfg))
        if cfg.async_ll_transport not in ("sdma", "lsa"):
            bad.append(
                f"async_ll_transport={cfg.async_ll_transport!r} (have 'sdma', 'lsa')"
            )
        if cfg.nodes > 1 and getattr(self, "_no_rdma_atomics", False):
            bad.append(
                "MORI_EP_DISABLE_RDMA_ATOMICS (cross-node AsyncLL signals with RDMA "
                "atomics; use v2 / v2_ll)"
            )
        if cfg.nodes > 1 and cfg.async_ll_transport == "lsa":
            bad.append(
                "async_ll_transport='lsa' with gpu_per_node="
                f"{cfg.gpu_per_node} < world_size={cfg.world_size}: peer stores "
                "reach only ranks inside this one's flat LSA window. Use 'sdma', "
                "whose cross-node peers go over ccoGda"
            )
        # Without this the communicator comes back with zero SDMA queues and every
        # put is a silent no-op -- the tokens never move and the receiver spins on
        # a count that never arrives. A hang with no message is the worst way to
        # learn about an unset environment variable.
        if cfg.async_ll_transport == "sdma" and os.environ.get(
            "MORI_ENABLE_SDMA", ""
        ) not in ("1", "true", "True"):
            bad.append(
                "MORI_ENABLE_SDMA is not set: cco creates no SDMA queues without "
                "it and every AsyncLL transfer would be a no-op (or use "
                "async_ll_transport='lsa', which needs no engine)"
            )
        if cfg.async_ll_segmented:
            bad.extend(self._asyncll_segmented_unsupported(cfg))
        return tuple(bad)

    def _plan_requests(self, cfg):
        """(dispatch, combine) request fields every plan of this op shares."""
        common = dict(
            world_size=cfg.world_size,
            max_tok_per_rank=cfg.max_num_inp_token_per_rank,
            num_expert_per_rank=cfg.num_experts_per_rank,
            num_expert_per_token=cfg.num_experts_per_token,
            max_recv=cfg.effective_max_recv,
            use_weights=True,
        )
        # The two legs are separate Plans, so each carries its own dtype and its own
        # element count -- which is what makes an asymmetric config (fp8/fp4 in,
        # bf16 out) just two ordinary kernels. hiddenDim is "elements of THIS leg's
        # dtype", so fp4 halves it: 2 e2m1 live in one transported byte.
        disp = dict(
            common,
            hidden_dim=cfg.hidden_dim // 2 if cfg.is_fp4 else cfg.hidden_dim,
            dtype=cfg.dispatch_dtype,
            # Dword-padded: the kernel copies the row as dwords, and EpCfgIsValid
            # rejects a Cfg whose row is not a whole number of them.
            scale_bytes=self._scale_i32(cfg) * 4,
        )
        if self._card is not None:
            disp["card_dedup"] = True
            disp["card_combine"] = True
            if self._card["pull_blocks"]:
                disp["card_pull_blocks"] = self._card["pull_blocks"]
        # A tray of whole cards, up to 4 ranks, does without. Past 8 ranks the wait is a round of
        # signals of its own, and a quantized push combine, which reads no peer, is spared it.
        pulls = cfg.quant_type not in _PUSH_QUANT_TYPES
        if (
            self._is1250
            and (cfg.world_size > 4 or tuning.split_card())
            and (cfg.world_size <= 8 or pulls)
        ):
            disp["wait_peers_out"] = True
        comb = dict(common, hidden_dim=cfg.hidden_dim, dtype=cfg.combine_dtype)
        if self._is1250:
            for field, on in _PUSH_REQUEST.get(cfg.quant_type, ()):
                comb[field] = bool(on)
        elif cfg.quant_type != "none":
            comb["combine_scatter_q_group"] = cfg.quant_group
            if cfg.quant_element == "fp4":
                comb["combine_scatter_fp4"] = True
        elif cfg.is_scatter:
            comb["combine_scatter_plain"] = True
        if self._card is not None and cfg.quant_type in _CARD_QUANT_TYPES:
            comb["card_combine"] = True
        geom = self._ll128_geom
        if geom is not None and "dispatch" in geom:
            disp.update(
                ll128=True,
                combine_fp4=comb.get("combine_fp4", False),
                combine_fp8=comb.get("combine_fp8", False),
                ll128_dedup=self._ll128_dedup,
            )
            comb["ll128"] = True
        elif geom is not None:
            comb["ll128_combine_only"] = True
        return disp, comb

    def _ll128_requests(self, cfg):
        split = self._ll128_split
        if split is None:
            return None
        n = split["max_tok"]
        disp, comb = self._plan_requests(cfg)
        ll = dict(max_tok_per_rank=n, max_recv=cfg.world_size * n, ll128=True)
        (disp_b, disp_w), (comb_b, comb_w) = split["dispatch"], split["combine"]
        return (
            dict(
                disp,
                **ll,
                card_dedup=False,
                card_pull_blocks=0,
                card_combine=False,
                ll128_dedup=self._ll128_dedup,
                combine_fp4=comb.get("combine_fp4", False),
                combine_fp8=comb.get("combine_fp8", False),
                call_tok_max=n,
                block_num=disp_b,
                warp_per_block=disp_w,
            ),
            dict(
                {k: v for k, v in comb.items() if k != "card_combine"},
                **ll,
                block_num=comb_b,
                warp_per_block=comb_w,
            ),
        )

    def _asyncll_quant_unsupported(self, cfg) -> list[str]:
        """The quantized AsyncLL combine: the scatter's fp8 wire codec in the
        compact SDMA combine's SendCopy / RecvCopy, on one wave64 node."""
        q = cfg.quant_type
        if q not in _ASYNCLL_QUANT_GROUPS or not self._arch.startswith(
            ("gfx942", "gfx950")
        ):
            return [
                f"quant_type={q!r} on {self._arch} (AsyncLL serves "
                f"{', '.join(_ASYNCLL_QUANT_GROUPS)} on gfx942/gfx950)"
            ]
        bad = []
        if cfg.async_ll_transport != "sdma" or cfg.nodes > 1:
            bad.append(
                f"quant_type={q!r} needs async_ll_transport='sdma' on one node: only "
                "that combine quantizes"
            )
        if cfg.combine_dtype != torch.bfloat16:
            bad.append(
                f"quant_type={q!r} with combine dtype {cfg.combine_dtype} (bf16 only)"
            )
        if cfg.hidden_dim % 128:
            bad.append(
                f"quant_type={q!r} needs hidden_dim % 128 == 0, got {cfg.hidden_dim}"
            )
        try:
            direct = self._asyncll_direct(
                self._asyncll_options(cfg, self._arch)[0], cfg, self._arch
            )
        except ValueError:
            direct = False  # reported when the kernels are built
        if direct:
            bad.append(
                f"quant_type={q!r} with MORI_ASYNCLL_DIRECT=1: direct combine sends the "
                "expert output in place, unquantized"
            )
        return bad

    def _asyncll_segmented_unsupported(self, cfg) -> list[str]:
        bad = []
        if cfg.quant_type != "none":
            bad.append(
                "async_ll_recv_layout='segmented' with a quant_type: the segmented "
                "combine sends the expert output in place, with no pass to quantize it"
            )
        if cfg.async_ll_transport != "sdma" or cfg.nodes > 1:
            bad.append(
                "async_ll_recv_layout='segmented' needs async_ll_transport='sdma' on one node: its "
                "transfer posts one SDMA packet per field to each peer"
            )
        if cfg.world_size < 2:
            bad.append(
                "async_ll_recv_layout='segmented' needs world_size >= 2: an empty row points at "
                "another rank's expert"
            )
        if cfg.world_size > 64:
            bad.append(
                "async_ll_recv_layout='segmented' supports world_size <= 64: the receive "
                "finalize stages one count per source in a 64-entry LDS array"
            )
        if (cfg.scale_dim * cfg.scale_type_size) % 4:
            bad.append(
                "async_ll_recv_layout='segmented' needs a whole number of dwords per scale row"
            )
        return bad

    @classmethod
    def _quant_formats(cls, arch):
        # gfx125x pushes; gfx942/gfx950 scatter an fp8 wire, and gfx950 an e2m1 one too.
        if is_gfx125x_arch(arch):
            return _PUSH_QUANT_TYPES
        if arch.startswith("gfx950"):
            return _SCATTER_QUANT_TYPES + _SCATTER_FP4_QUANT_TYPES
        return _SCATTER_QUANT_TYPES

    def _unsupported(self, cfg) -> tuple[str, ...]:
        """Everything this backend cannot do, checked before anything is built."""
        if self._v2sdma:
            return self._v2sdma_unsupported(cfg)
        if cfg.async_ll:
            return self._asyncll_unsupported(cfg)
        if cfg.is_internode:
            return self._internode_unsupported(cfg)
        bad = []
        if cfg.dispatch_dtype not in _DISPATCH_DTYPES:
            bad.append(
                f"dispatch dtype {cfg.dispatch_dtype} (have bf16, fp32, fp8, fp4)"
            )
        if cfg.combine_dtype not in _COMBINE_DTYPES:
            bad.append(f"combine dtype {cfg.combine_dtype} (have bf16, fp32)")
        q = cfg.quant_type
        refused = self._quant_refusal(cfg, self._arch)
        bad.extend(refused)
        if cfg.is_scatter and q == "none" and self._is1250:
            bad.append(
                f"combine_mode='scatter' without a quant type on {self._arch} (gather "
                f"only, or the push quant types {self._quant_formats(self._arch)})"
            )
        if q != "none" and not refused:
            if cfg.combine_dtype != torch.bfloat16:
                bad.append(
                    f"quant_type={q!r} with combine dtype {cfg.combine_dtype} "
                    "(bf16 only)"
                )
            elif cfg.hidden_dim % (256 if self._is1250 else 128):
                bad.append(
                    f"quant_type={q!r} with hidden_dim={cfg.hidden_dim} "
                    f"(needs a multiple of {256 if self._is1250 else 128})"
                )
        if cfg.enable_std_moe:
            if self._is1250:
                bad.append("enable_std_moe (gfx942/gfx950 only)")
            elif (
                cfg.dispatch_dtype is not torch.bfloat16
                or cfg.combine_dtype is not torch.bfloat16
            ):
                bad.append(
                    f"enable_std_moe with dtype {cfg.dispatch_dtype} (bf16 only)"
                )
            elif cfg.is_scatter:
                bad.append("enable_std_moe with combine_mode='scatter' (gather only)")
            elif cb.local_plan("ep_convert_dispatch") is None:
                bad.append(
                    "enable_std_moe (libmori_ops_v2.so predates the StdMoE kernels; "
                    "rebuild it)"
                )
            elif why := self._local_refusal(
                cfg, "ep_convert_dispatch", "ep_convert_combine"
            ):
                bad.append(f"enable_std_moe: {why}")
        # The kernel walks the source scale rows with the PADDED dword stride, so
        # a caller row that is not itself a whole number of dwords would be read
        # at the wrong pitch. _scale_i32 rounds up, which hides that from the Cfg
        # validator -- check the caller's own width here instead.
        raw_scale_bytes = cfg.scale_dim * cfg.scale_type_size
        if raw_scale_bytes % 4:
            bad.append(
                f"per-token scale row of {raw_scale_bytes} B "
                f"(scale_dim={cfg.scale_dim} x {cfg.scale_type_size}); "
                "the row must be a whole number of dwords"
            )
        # Only the portable body drops the slots past a shrunk cap; the gfx125x
        # body would encode them onto the next peer.
        worst = cfg.world_size * cfg.max_num_inp_token_per_rank
        if self._is1250 and cfg.effective_max_recv < worst:
            bad.append(
                f"max_total_recv_tokens below the worst case "
                f"({cfg.effective_max_recv} < {worst}); token dropping is not "
                "implemented on gfx125x"
            )
        return tuple(bad)

    _INTERNODE_DTYPE = {
        torch.bfloat16: "bf16",
        torch.float32: "f32",
        torch.float8_e4m3fnuz: "fp8_fnuz",
        torch.float8_e4m3fn: "fp8_ocp",
        torch.float4_e2m1fn_x2: "fp4",  # packed dispatch only; see _internode_unsupported
    }

    # Pass order is the single source for both plan construction and launch.
    # Common passes share a plan across families at the same geometry.
    _INTERNODE_SEQ = {
        ("dispatch", "v2"): ("copystaging", "dispatch"),
        ("dispatch", "v2_ll"): ("copystaging", "dispatch_ll"),
        ("combine", "v2"): ("combinesync", "combine", "combineall"),
        ("combine", "v2_ll"): ("combinesync", "combine_ll", "combineall"),
    }

    def _internode_request(
        self,
        cfg,
        dtype_tag,
        block_num,
        warp_per_block,
        rdma_block_num,
        active_qps,
        num_qp_to_drain,
    ):
        # Each phase uses its own dtype. FP4 dispatch counts packed bytes,
        # while combine and the shared arena keep the logical hidden dimension.
        return dict(
            worldSize=cfg.world_size,
            hiddenDim=cfg.hidden_dim // 2 if dtype_tag == "fp4" else cfg.hidden_dim,
            scaleDim=cfg.scale_dim,
            scaleTypeSize=cfg.scale_type_size,
            maxTokenTypeSize=cfg.max_token_type_size,
            maxNumInpTokenPerRank=cfg.max_num_inp_token_per_rank,
            numExpertPerRank=cfg.num_experts_per_rank,
            numExpertPerToken=cfg.num_experts_per_token,
            maxTotalRecvTokens=cfg.max_total_recv_tokens,
            gpuPerNode=cfg.gpu_per_node,
            # The kernel's ACTIVE count; the allocation lives in the DevComm.
            numQpPerPe=active_qps,
            numQpToDrain=num_qp_to_drain,
            noRdmaAtomics=getattr(self, "_no_rdma_atomics", False),
            windowUncached=getattr(self, "_window_uncached", False),
            quantType=(
                cfg.quant_type.replace("_", "").lower()
                if cfg.quant_type != "none"
                else "none"
            ),
            dtype=dtype_tag,
            blockNum=block_num,
            warpPerBlock=warp_per_block,
            rdmaBlockNum=rdma_block_num,
            mpCount=self._multi_processor_count,
        )

    def _internode_static_args(self):
        """The window handle, the region offsets and the local pointers.

        Everything here is fixed for the life of the op, so it is built once and
        merged with the per-launch values at each call. Memoised because it is
        NOT free at launch scale: thirty-odd arena lookups and data_ptr() calls
        per pass sequence, on a path where the host is already the thing the GPU
        waits for.
        """
        cached = getattr(self, "_internode_static_cache", None)
        if cached is not None:
            return cached
        arena = self.arena
        offset = arena.offset
        has_scales = arena.has("out_scales")

        def ptr(tensor):
            return 0 if tensor is None else tensor.data_ptr()

        # v1 leftovers a direct AsyncLL arena drops; only the v1 kernels read them.
        def offset_or_0(name):
            return offset(name) if arena.has(name) else 0

        self._internode_static_cache = dict(
            window=arena.handle,
            offDispatchInp=offset_or_0("inter_dispatch_inp"),
            offCombineInp=offset("inter_combine_inp"),
            offStaging=offset("inter_staging"),
            offDispatchOut=offset("inter_dispatch_out"),
            offCombineOut=offset("inter_combine_out"),
            offDispatchStaging=offset("inter_dispatch_staging"),
            offInpWeights=offset_or_0("inp_weights"),
            offDispatchOutWeights=offset("dispatch_out_weights"),
            offCombineOutWeights=offset_or_0("combine_out_weights"),
            offOutIndices=offset("out_indices"),
            offRecvTokenNum=offset("recv_token_num"),
            offNodeRecvTokenNum=offset_or_0("node_recv_token_num"),
            offDispTokOffset=offset_or_0("disp_tok_offset"),
            offDispTokIdToSrcTokId=offset("disp_tok_id_to_src_tok_id"),
            offCrossDeviceBarrier=offset("cross_device_barrier"),
            offChunkFlag=offset_or_0("inter_node_chunk_flag"),
            # Absent, not zero-sized, when the transport is off; the kernel gates
            # on cfg.scaleDim and never dereferences it.
            offOutScales=offset("out_scales") if has_scales else 0,
            # AsyncLL's SDMA source word for the small count/epoch writes. Absent
            # from the other families' arenas, where the kernels never read it.
            offSendCount=offset("send_count") if arena.has("send_count") else 0,
            offCombineStaging=(
                offset("inter_combine_staging")
                if arena.has("inter_combine_staging")
                else 0
            ),
            rank=self.cfg.rank,
            lsaBase=self.lsa_base,
            sdmaQueueOffset=self._sdma_queue_offset,
            dispDestTokIdMap=0,  # per-launch: the base passes token_dest_map or routing_dest_map
            interNodeDispDestTokIdMap=ptr(self.inter_disp_dest_tok_id_map),
            interNodeDispSendMap=ptr(self.inter_disp_send_map),
            interNodeChunkFlagCombine=ptr(self.inter_chunk_flag_combine),
            destPeTokenCounter=ptr(self.dest_pe_counter),
            blockFlagCounter=ptr(self.block_flag_counter),
            totalRecvTokenNum=ptr(self.total_recv),
            dispatchGridBarrier=ptr(self.dispatch_barrier),
            interNodeBlocksBarrier=ptr(self.inter_blocks_barrier),
            crossDeviceBarrierFlag=ptr(self.cross_device_flag),
            dispReceiverIdxMap=ptr(self.disp_receiver_idx_map),
            trafficStats=(
                0 if self._traffic_stats is None else self._traffic_stats.device_ptr
            ),
            # The HOST struct, not DevCommHandle.ptr (the device-side copy): the args
            # embed a ccoDevComm by value, so the binding memcpys from host memory.
            devComm=self._dev_comm._dev_comm.host_ptr,
        )
        return self._internode_static_cache

    # -- AsyncLL ---------------------------------------------------------
    #
    # Nine passes in four groups. The grouping IS the feature: dispatch_send
    # returns as soon as its three kernels are enqueued, and the ccoSdma copies
    # they posted drain while the caller runs whatever comes next.
    # The two transfer passes are named per transport; everything else is shared.
    _ASYNCLL_SEQ_TEMPLATE = {
        "dispatch_send": (
            "dispatch_slotassign",
            "dispatch_sendcopy",
            "dispatch_sendtransfer{sfx}",
        ),
        "dispatch_recv": ("dispatch_recvtransfer{sfx}", "dispatch_recvcopy"),
        "combine_send": ("combine_sendcopy", "combine_sendtransfer{sfx}"),
        "combine_recv": ("combine_recvtransfer{sfx}", "combine_recvcopy"),
    }

    # LSA's dispatch send is two passes, not three. The staging hop exists so
    # ccoSdma has a local contiguous source to hand the engine; a peer store does
    # not need one, so the gather addresses the peer itself and the bulk copy --
    # a whole pass over the payload -- is gone. The fused kernel also publishes
    # the counts, which is all SendTransferLsa did besides copying.
    _ASYNCLL_SEQ_DISPATCH_SEND_LSA = (
        "dispatch_slotassign",
        "dispatch_sendcopy_lsa",
    )

    # Segmented rounds (async_ll_recv_layout, SDMA only): the expert reads the
    # landing segments, so dispatch's RecvCopy becomes a finalize pass, and the
    # segmented expert output is sent in place, so combine has no SendCopy.
    _ASYNCLL_SEG_SEQ = {
        "dispatch_send": (
            "dispatch_slotassign",
            "dispatch_sendcopy_seg",
            "dispatch_sendtransfer_seg",
        ),
        "dispatch_recv": ("dispatch_recvtransfer", "dispatch_recvfinalize_seg"),
        "combine_send": ("combine_sendtransfer_seg",),
        "combine_recv": ("combine_recvtransfer", "combine_recvcopy_seg"),
    }

    @classmethod
    def _asyncll_seg_seq(cls, mode, fuse_meta):
        seq = dict(cls._ASYNCLL_SEG_SEQ)
        # Fused metadata (_asyncll_fuse_meta): SlotAssign and SendTransferSeg do SendCopySeg's work.
        if fuse_meta:
            seq["dispatch_send"] = ("dispatch_slotassign", "dispatch_sendtransfer_seg")
        if mode == 2:
            # Fused receive: each copy pass waits for the counts itself.
            seq["dispatch_recv"] = ("dispatch_recvfinalize_seg",)
            seq["combine_recv"] = ("combine_recvcopy_seg",)
        return seq

    @staticmethod
    def _asyncll_options(cfg, arch):
        # Resolve once per op. Shared copy passes also serve LSA, so topology
        # alone cannot select the SDMA notification protocol in native code.
        if cfg.async_ll_transport != "sdma" or cfg.nodes != 1:
            return 0, False

        def flag(name, default):
            value = os.environ.get(name, "1" if default else "0")
            if value not in ("0", "1"):
                raise ValueError(f"{name} must be '0' or '1', got {value!r}")
            return value == "1"

        # On by default where it has been measured to win: gfx1250 (either code
        # target), and gfx950 (MI355X), where it beat legacy at every token count,
        # most with two overlapping streams.
        early = flag(
            "MORI_ASYNCLL_EARLY_NOTIFY", arch in ("gfx950", "gfx1250", "gfx1250-strict")
        )
        fused = flag("MORI_ASYNCLL_FUSED_RECV", False)
        skip_reset = flag("MORI_ASYNCLL_SKIP_RESET", early)
        if (fused or skip_reset) and not early:
            raise ValueError(
                "MORI_ASYNCLL_FUSED_RECV and MORI_ASYNCLL_SKIP_RESET require "
                "MORI_ASYNCLL_EARLY_NOTIFY=1"
            )
        # Must match EpInterNodeCfg::asyncLlMode: legacy, early, fused wait.
        return (2 if fused else int(early)), skip_reset

    @staticmethod
    def _asyncll_direct(mode, cfg=None, arch=""):
        # Direct sources: the copy engines read the caller's tokens in place (dispatch input
        # and scales, combine input) instead of a gathered staging copy, so none may be written
        # until the matching recv. Rides on early notification; mode 0 means this op has none
        # (another transport, several nodes, or MORI_ASYNCLL_EARLY_NOTIFY=0). Unset, it is on
        # for the segmented layout on gfx950 without a quantized combine (`cfg` resolved, so
        # every rank and per_rank_vmm agree), and compact reserve turns it on for the compact
        # one (_asyncll_reserve); MORI_ASYNCLL_DIRECT=0 / 1 decides otherwise.
        value = os.environ.get("MORI_ASYNCLL_DIRECT", "")
        if value not in ("", "0", "1"):
            raise ValueError(f"MORI_ASYNCLL_DIRECT must be '0' or '1', got {value!r}")
        if mode == 0:
            return False
        if value:
            return value == "1"
        return bool(
            cfg is not None
            and cfg.async_ll_segmented
            and cfg.quant_type == "none"
            and arch.startswith("gfx950")
        )

    @staticmethod
    def _asyncll_reserve(mode, cfg, arch):
        # Compact reserve: a compact op whose senders reserve their rows' range in each
        # receiver's packed output (one remote fetch_add per peer) and place them there, so
        # dispatch_recv copies nothing. Direct sources and fused metadata come with it. Only a
        # compact op (`cfg` resolved, so every rank and per_rank_vmm agree) with early
        # notification (mode >= 1: single-node SDMA) can run it; others ignore the variable, as
        # they do the other SDMA options. There, MORI_ASYNCLL_COMPACT_RESERVE unset turns it on
        # on gfx950 without a quant_type unless MORI_ASYNCLL_DIRECT or MORI_ASYNCLL_FUSE_META is
        # 0; "0" turns it off; "1" raises where it cannot run instead of falling back.
        value = os.environ.get("MORI_ASYNCLL_COMPACT_RESERVE", "")
        if value not in ("", "0", "1"):
            raise ValueError(
                f"MORI_ASYNCLL_COMPACT_RESERVE must be '0' or '1', got {value!r}"
            )
        if value == "0" or mode == 0 or cfg.async_ll_segmented:
            return False
        bad = []
        if cfg.quant_type != "none":
            bad.append("quant_type 'none'")
        if not arch.startswith("gfx950"):
            bad.append(f"gfx950 (this is {arch or 'unknown'})")
        for name in ("MORI_ASYNCLL_DIRECT", "MORI_ASYNCLL_FUSE_META"):
            if os.environ.get(name) == "0":
                bad.append(f"{name} unset or 1")
        if bad and value == "1":
            raise ValueError("MORI_ASYNCLL_COMPACT_RESERVE=1 needs " + ", ".join(bad))
        return not bad

    @staticmethod
    def _asyncll_fuse_meta(direct, segmented, reserve=False):
        # MORI_ASYNCLL_FUSE_META (default 1; direct, segmented or compact reserve): SlotAssign and
        # SendTransferSeg do SendCopySeg's work; the result is also the kernels' define.
        value = os.environ.get("MORI_ASYNCLL_FUSE_META", "1")
        if value not in ("0", "1"):
            raise ValueError(
                f"MORI_ASYNCLL_FUSE_META must be '0' or '1', got {value!r}"
            )
        return value == "1" and bool(direct) and (bool(segmented) or bool(reserve))

    @staticmethod
    def _asyncll_fused_recv_blocks(mode, device_index=0, mp_count=0):
        # Grid ceiling for the fused receive copies; 0 lets the native factory
        # pick half the device. MORI_ASYNCLL_FUSED_RECV_BLOCKS is only a tuning
        # override: the default exists so that fusion cannot starve another
        # stream's sends into a deadlock. The old name, _CTAS, is still read.
        name = "MORI_ASYNCLL_FUSED_RECV_BLOCKS"
        if name not in os.environ and "MORI_ASYNCLL_FUSED_RECV_CTAS" in os.environ:
            name = "MORI_ASYNCLL_FUSED_RECV_CTAS"
        value = os.environ.get(name, "0")
        try:
            blocks = int(value)
        except ValueError:
            blocks = -1
        if blocks < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        if mode != 2:
            return 0
        if blocks > 0:
            return blocks
        # "Half the device" has to mean half of what this process can use. The
        # native default is mpCount / 2, and mpCount is the whole device even when
        # HSA_CU_MASK leaves the process a fraction of it: at 64 of 256 CUs two
        # 128-block fused grids fill every slot, and the ranks deadlock as if there
        # were no ceiling at all.
        usable = _hsa_cu_mask_cus(device_index, mp_count)
        if usable is not None and 0 < usable < mp_count:
            return max(usable // 2, 1)
        return 0

    # Compact reserve (_asyncll_reserve): SlotAssign also reserves, SendTransferSeg places rows
    # and fields in the receiver's packed output, and the receive is the finalize's epilogue.
    _ASYNCLL_RESERVE_SEQ = {
        "dispatch_send": ("dispatch_slotassign", "dispatch_sendtransfer_seg"),
        "dispatch_recv": ("dispatch_recvtransfer", "dispatch_recvfinalize_seg"),
        "combine_send": ("combine_sendtransfer",),
        "combine_recv": ("combine_recvtransfer", "combine_recvcopy"),
    }

    @classmethod
    def _asyncll_seq(cls, cfg, mode=0, direct=False, reserve=False):
        if reserve:
            seq = dict(cls._ASYNCLL_RESERVE_SEQ)
            if mode == 2:
                seq["dispatch_recv"] = ("dispatch_recvfinalize_seg",)
                seq["combine_recv"] = ("combine_recvcopy",)
            return seq
        lsa = cfg.async_ll_transport == "lsa"
        sfx = "_lsa" if lsa else ""
        seq = {
            group: tuple(n.format(sfx=sfx) for n in names)
            for group, names in cls._ASYNCLL_SEQ_TEMPLATE.items()
        }
        # The unfused LSA sequence is reachable through MORI_ASYNCLL_LSA_FUSED=0
        # so the fusion can be A/B'd against it on one box in one container.
        # Comparing against the pre-fusion numbers recorded elsewhere would be
        # comparing across machines, which on these parts is enough to move a
        # single-digit effect either way.
        if lsa and os.environ.get("MORI_ASYNCLL_LSA_FUSED", "1") != "0":
            seq["dispatch_send"] = cls._ASYNCLL_SEQ_DISPATCH_SEND_LSA
        if mode == 2:
            seq["dispatch_recv"] = ("dispatch_recvcopy",)
            seq["combine_recv"] = ("combine_recvcopy",)
        # Direct sources: combine sends the expert output in place and stages its own
        # words, so it has no SendCopy (dispatch's SendCopy writes only the metadata).
        if direct:
            seq["combine_send"] = ("combine_sendtransfer",)
        return seq

    # Which leg's dtype each pass is compiled for, the rule
    # _build_internode_kernels applies per phase: compiling a combine pass with
    # the dispatch dtype is how an fp8 dispatch ends up writing half the bytes a
    # bf16 combine view reads.
    @staticmethod
    def _asyncll_leg(group):
        return "dispatch" if group.startswith("dispatch") else "combine"

    def _asyncll_request(self, cfg, dtype_tag, block_num, warp_per_block):
        # AsyncLL stripes over its active QPs and quiets them itself; the v2
        # drain count is not read by its kernels.
        request = self._internode_request(
            cfg,
            dtype_tag,
            block_num,
            warp_per_block,
            rdma_block_num=0,
            active_qps=tuning.resolve_active_qps(cfg),
            num_qp_to_drain=0,
        )
        # The AsyncLL specs derive every grid themselves -- the copy passes from
        # mpCount, the transfer passes from worldSize -- so the device's CU count
        # has to reach them. The internode request never carries it because its
        # geometry table supplies grids directly.
        request["mpCount"] = self._multi_processor_count
        # AsyncLL has no write-signalling variant; cross-node ones are refused in the gate.
        request["noRdmaAtomics"] = False
        request["asyncLlMode"] = self._asyncll_mode
        request["asyncLlDirect"] = self._asyncll_direct_on
        request["asyncLlFuseMeta"] = self._asyncll_fuse_meta_on
        request["asyncLlCompactReserve"] = self._reserve_on()
        # Grid ceilings for the send- and receive-side copy passes; 0 = the whole device.
        for side, field in (
            ("SEND", "asyncLlSendBlocks"),
            ("RECV", "asyncLlRecvBlocks"),
        ):
            name = f"MORI_ASYNCLL_{side}_BLOCKS"
            value = os.environ.get(name, "0")
            try:
                blocks = int(value)
            except ValueError:
                blocks = -1
            if blocks < 0:
                raise ValueError(
                    f"{name} must be a non-negative integer, got {value!r}"
                )
            request[field] = blocks
        request["asyncLlFusedRecvBlocks"] = self._asyncll_fused_blocks
        return request

    @staticmethod
    def _asyncll_blocks_schedule(side):
        # MORI_ASYNCLL_{SEND,RECV}_BLOCKS_SCHEDULE="tokens:blocks,...": the grid cap per call by
        # token count. A call takes the first bucket with T <= tokens (ascending); tokens 0
        # matches any T and goes last. blocks 0 = uncapped. A T past every bound keeps
        # MORI_ASYNCLL_{side}_BLOCKS. None when unset or empty.
        name = f"MORI_ASYNCLL_{side}_BLOCKS_SCHEDULE"
        buckets = {}
        for item in (x.strip() for x in os.environ.get(name, "").split(",")):
            if not item:
                continue
            try:
                bound, blocks = (int(v) for v in item.split(":"))
            except ValueError:
                bound = blocks = -1
            if bound < 0 or blocks < 0:
                raise ValueError(
                    f"{name} takes 'tokens:blocks' pairs of non-negative integers, got {item!r}"
                )
            if bound in buckets:
                raise ValueError(f"{name} lists the token bound {bound} twice")
            buckets[bound] = blocks
        if not buckets:
            return None
        return tuple(sorted(buckets.items(), key=lambda b: (b[0] == 0, b[0])))

    @staticmethod
    def _asyncll_pick_bucket(buckets, num_tokens):
        # buckets: ((bound, group), ...) ascending; the last bound is None (any T).
        for bound, group in buckets:
            if bound is None or num_tokens <= bound:
                return group

    def _build_asyncll_buckets(self, cfg, request_for, plans_by_pass, layouts):
        """Launch groups per token bucket of the BLOCKS_SCHEDULE envs.

        `layouts` is ((sequences, groups), ...); returns one dict per entry, group ->
        ((bound or None, launch group), ...), empty when neither env is set. A group
        whose every bucket resolves to its single-cap plans is left out. The caps
        only change launch geometry, which is not rendered, so a bucket plan loads the
        module its pass's single-cap plan already loaded: everything is built here, at
        construction, and a launch (or a graph capture) only picks a group.
        """
        from mori.jit.v2 import plan_api

        schedules = {
            "send": self._asyncll_blocks_schedule("SEND"),
            "recv": self._asyncll_blocks_schedule("RECV"),
        }
        out = [{} for _ in layouts]
        if not any(schedules.values()):
            return out
        field = {"send": "asyncLlSendBlocks", "recv": "asyncLlRecvBlocks"}

        def shape(info):
            return info["gridX"], info["blockX"], info["sharedBytes"]

        # One plan per (pass, launch shape): a pass the cap does not reach, or a cap
        # that resolves to a grid already built, reuses that plan.
        by_shape = {(n, *shape(p.info)): p for n, p in plans_by_pass.items()}
        desc = []
        for (sequences, groups), buckets_out in zip(layouts, out):
            for group, names in sequences.items():
                side = "send" if group.endswith("_send") else "recv"
                schedule = schedules[side]
                if not schedule:
                    continue
                base = request_for(group)
                single = [plans_by_pass[n] for n in names]
                buckets, lines = [], []
                for bound, blocks in schedule:
                    request = dict(base, **{field[side]: blocks})
                    plans = []
                    for name in names:
                        plan_t = cb.asyncll_plan(name)
                        key = (name, *shape(plan_t.describe(**request)))
                        plan = by_shape.get(key)
                        if plan is None:
                            plan = plan_t(**request)
                            if (
                                plan.info["cacheDir"]
                                != plans_by_pass[name].info["cacheDir"]
                            ):
                                plan.close()
                                raise RuntimeError(
                                    f"AsyncLL {name}: {field[side]}={blocks} built a second "
                                    "module; the block caps must stay geometry-only"
                                )
                            plan.bind(rdmaBlockNum=0, replayMode=0)
                            self._plans.append(plan)
                            by_shape[key] = plan
                        plans.append(plan)
                    # Same plans as the single cap: launch the op's own group.
                    launch = (
                        groups[group]
                        if plans == single
                        else plan_api.make_launch_group(plans)
                    )
                    buckets.append((bound or None, launch))
                    lines.append(
                        f"{group} T<={bound or 'any'}: grid "
                        + "/".join(str(p.info["gridX"]) for p in plans)
                    )
                if buckets[-1][0] is not None:
                    # Past every bound: the op's single-cap group.
                    buckets.append((None, groups[group]))
                    lines.append(
                        f"{group} T>{buckets[-2][0]}: MORI_ASYNCLL_{side.upper()}_BLOCKS"
                    )
                # Every bucket is the single-cap group: launch as without a schedule.
                if all(launch is groups[group] for _, launch in buckets):
                    continue
                buckets_out[group] = tuple(buckets)
                desc.extend(lines)
        if cfg.rank == 0 and desc:
            logger.info("AsyncLL block schedule: %s", "; ".join(dict.fromkeys(desc)))
        return out

    def _build_asyncll_kernels(self, cfg) -> KernelSet:
        from mori.jit.v2 import plan_api

        leg_dtype = {
            "dispatch": self._INTERNODE_DTYPE[cfg.dispatch_dtype],
            "combine": self._INTERNODE_DTYPE[cfg.combine_dtype],
        }
        block_num = cfg.dispatch_block_num
        warp_per_block = cfg.warp_num_per_block

        plans_by_pass = {}
        # Mode and direct were resolved in __init__, before the arena was sized; a
        # non-direct kernel on a direct arena would overrun inter_staging.
        if self._asyncll_direct_on != self._arena_direct:
            raise RuntimeError(
                f"AsyncLL direct={self._asyncll_direct_on} differs from the "
                f"direct={self._arena_direct} the arena was sized with"
            )
        if self._asyncll_reserve_on != self._arena_reserve:
            raise RuntimeError(
                f"AsyncLL compact reserve={self._asyncll_reserve_on} differs from the "
                f"reserve={self._arena_reserve} the arena was sized with"
            )
        self._asyncll_fuse_meta_on = self._asyncll_fuse_meta(
            self._asyncll_direct_on, cfg.async_ll_segmented, self._asyncll_reserve_on
        )
        self._asyncll_fused_blocks = self._asyncll_fused_recv_blocks(
            self._asyncll_mode, self._device_index, self._multi_processor_count
        )
        sequences = self._asyncll_seq(
            cfg, self._asyncll_mode, self._asyncll_direct_on, self._asyncll_reserve_on
        )
        seg_sequences = (
            self._asyncll_seg_seq(self._asyncll_mode, self._asyncll_fuse_meta_on)
            if cfg.async_ll_segmented
            else {}
        )

        def pass_request(group):
            leg = self._asyncll_leg(group)
            request = self._asyncll_request(
                cfg, leg_dtype[leg], block_num, warp_per_block
            )
            # AsyncLL's kernels never read quantType; a quantized op tells only its
            # combine passes the wire's group size, so the dispatch passes keep
            # their modules.
            request["quantType"] = "none"
            if leg == "combine":
                request["combineQGroup"] = _ASYNCLL_QUANT_GROUPS.get(cfg.quant_type, 0)
            return request

        for group, names in [*sequences.items(), *seg_sequences.items()]:
            for name in names:
                if name in plans_by_pass:
                    continue
                request = pass_request(group)
                plan = cb.asyncll_plan(name)(**request)
                # Neither varies for AsyncLL: there is one geometry per op, and
                # this backend has no replay path. Bound rather than passed so the
                # value is written into the plan's struct once instead of per
                # launch.
                plan.bind(rdmaBlockNum=0, replayMode=0)
                plans_by_pass[name] = plan
                self._plans.append(plan)
        self._asyncll_groups = {
            group: plan_api.make_launch_group([plans_by_pass[n] for n in names])
            for group, names in sequences.items()
        }
        self._asyncll_groups_seg = {
            group: plan_api.make_launch_group([plans_by_pass[n] for n in names])
            for group, names in seg_sequences.items()
        }
        self._asyncll_buckets, self._asyncll_buckets_seg = self._build_asyncll_buckets(
            cfg,
            pass_request,
            plans_by_pass,
            (
                (sequences, self._asyncll_groups),
                (seg_sequences, self._asyncll_groups_seg),
            ),
        )
        self._seg_layout = asyncll_seg_layout(cfg) if cfg.async_ll_segmented else None

        # AsyncLL compiles one geometry -- its specs derive each pass's grid from
        # mpCount and worldSize, so (block, warp) only sets the block width.
        # resolve_schedule gives it a single entry, so each table holds that one
        # spec and _pick returns it for every token count.
        def table(group):
            specs = (
                self._dispatch_specs
                if group.startswith("dispatch")
                else self._combine_specs
            )
            fn = self._wrap_asyncll(group)
            return {spec: fn for spec in specs}

        both = {
            "dispatch": self._wrap_asyncll("dispatch_send", "dispatch_recv"),
            "combine": self._wrap_asyncll("combine_send", "combine_recv"),
        }
        return KernelSet(
            # dispatch()/combine() stay available and simply run both halves back
            # to back, so a caller that does not want the seam sees the ordinary
            # API and the parity tests need no special case.
            dispatch={spec: both["dispatch"] for spec in self._dispatch_specs},
            combine={spec: both["combine"] for spec in self._combine_specs},
            dispatch_send=table("dispatch_send"),
            dispatch_recv=table("dispatch_recv"),
            combine_send=table("combine_send"),
            combine_recv=table("combine_recv"),
            dispatch_replay=None,
            stages_in_kernel=True,
            capabilities=frozenset({"gather", "scales", "async_ll"}),
        )

    def _wrap_asyncll(self, *groups):
        """Launch one or more AsyncLL pass groups against one filled arg struct.

        Same two-field memory as _wrap_internode and for the same reason: combine
        reads `tokenIndices` and the weights region that DISPATCH was handed, but
        the base's combine signature carries neither.
        """

        def run(*, input, num_tokens, dest_map, **kwargs):
            phase = "dispatch" if groups[0].startswith("dispatch") else "combine"
            stride = self._seg_stride
            if stride and "combine_send" in groups:
                input = self._seg_combine_input(input, stride)
            elif phase == "combine" and self._reserve_on():
                # Compact reserve reads the combine input until combine_recv, which reads the
                # copy combine_send made.
                input = self._stage_off_peer_written(
                    input, copy="combine_send" in groups
                )
            if phase == "dispatch":
                if groups[0] == "dispatch_recv":
                    # dispatch_recv() launches this half with only input/dest_map/
                    # num_tokens, but its copy pass gates the weight unpack on
                    # weightsBuf: reuse what the send half was handed, or the recv
                    # weights view is never written.
                    weights = getattr(self, "_asyncll_weights", None)
                    indices = getattr(self, "_asyncll_indices", None)
                else:
                    weights, indices = kwargs.get("weights"), kwargs.get("indices")
                    self._asyncll_weights = weights
                self._asyncll_has_weights = weights is not None
                self._asyncll_indices = indices
                weights_ptr = 0 if weights is None else weights.data_ptr()
                if (
                    weights_ptr == 0
                    and weights is not None
                    and "dispatch_recv" in groups
                ):
                    # A rank with no tokens of its own (empty weights, null data_ptr)
                    # still receives its peers' tokens, and the recv copy pass only
                    # uses weightsBuf as the gate for unpacking their weights. Keep
                    # it non-null; the send half reads nothing with 0 tokens.
                    weights_ptr = self.recv_weights().data_ptr()
            else:
                # AsyncLL does not fold weights on combine, and says so rather
                # than returning a zero tensor that looks like an answer.
                #
                # The fold the internode family does (EpCombineAll's second
                # WarpAccum) reads the weights back out of the COMBINE staging,
                # which carries topk floats per token alongside the hidden row.
                # AsyncLL's combine payload is hidden-only by design -- see
                # asyncll_regions -- so there is nothing to accumulate, and
                # widening it would add topk*4 bytes per token to the one
                # transfer this kernel family exists to make cheap. v1's AsyncLL
                # makes the same trade: low_latency_async.cpp writes weights on
                # dispatch and never on combine.
                if kwargs.get("want_weights", False):
                    raise NotImplementedError(
                        "AsyncLL combine does not produce output weights: its "
                        "combine payload carries no per-token metadata (v1's "
                        "AsyncLL is the same). Call combine() with weights=None, "
                        "or use a non-AsyncLL kernel family if you need the fold."
                    )
                weights_ptr = 0
                indices = getattr(self, "_asyncll_indices", None)

            # Only what varies; everything fixed for the op's lifetime was bound
            # onto the plans in _alloc_internode_buffers.
            args = dict(
                curRankNumToken=num_tokens,
                dispDestTokIdMap=dest_map.data_ptr(),
                tokenIndices=0 if indices is None else indices.data_ptr(),
                callTag=self._call[0],
                callHandle=self._call[1],
                inpTokenBuf=input.data_ptr(),
                weightsBuf=weights_ptr,
                scalesBuf=(
                    kwargs["scales"].data_ptr()
                    if kwargs.get("scales") is not None
                    else 0
                ),
            )
            if self.cfg.async_ll_segmented:
                # Bit 63 marks a segmented-capable op, so compact rounds on it
                # still exchange the mode word (asyncll::SegModeWord).
                args["segStride"] = SEG_CAPABLE_BIT | stride
            table = self._asyncll_groups_seg if stride else self._asyncll_groups
            buckets = self._asyncll_buckets_seg if stride else self._asyncll_buckets
            stream = _raw_stream(self._device_index)
            for group in groups:
                launch = table[group]
                schedule = buckets.get(group)
                if schedule:
                    # A segmented dispatch_recv walks world_size * S rows: pick by S.
                    t = stride if stride and group == "dispatch_recv" else num_tokens
                    launch = self._asyncll_pick_bucket(schedule, t)
                launch.launch(stream, **args)

        return run

    def _reachable_schedule(self, cfg):
        """Schedule rows a launch can select: those starting below the capacity."""
        rows = []
        for schedule in (self._schedule, self._ll_schedule):
            lower = 0
            for row in schedule:
                if lower >= cfg.max_num_inp_token_per_rank:
                    break
                rows.append(row)
                lower = row.max_tokens if row.max_tokens is not None else lower
        return rows

    def _set_segment_stride(self, stride, num_tokens, peak=None):
        if self._v2sdma:
            if stride:
                raise NotImplementedError("v2_sdma has no segmented dispatch")
            # The round hint picks kernels on both ends of every link: rank-uniform.
            if peak is None:
                self._v2sdma_warn_no_hint()
            self._v2sdma_hint = int(
                peak if peak is not None else self.cfg.max_num_inp_token_per_rank
            )
            return
        if not stride:
            self._seg_stride = 0
            return
        cfg = self.cfg
        if not cfg.async_ll_segmented:
            raise ValueError(
                "segment_stride needs an op built with async_ll_recv_layout='segmented'"
            )
        # Only the receive cap is checked here. It is the same on every rank, so a
        # stride past it fails on every rank before any of them launches -- as long
        # as S itself is the same on every rank, which the contract requires: compute
        # it from values every rank shares (e.g. the max token count after the DP
        # all-gather). A rank that alone passes a stride past the cap raises here
        # while the others enter the round and wait for it. The
        # field blocks are sized by max_num_inp_token_per_rank rows per source and
        # the reverse map and the expert output by effective_max_recv_per_rank,
        # which is at most that, so the cap is the binding bound.
        #
        # A stride below this rank's token count is NOT refused: the other ranks
        # would launch the round and wait in the receive forever. The send pass
        # drops the rows past the stride instead and counts the round as an
        # overflow (segment_error_counts()), so the caller sees a wrong round, not
        # a hang.
        cap = cfg.effective_max_recv_per_rank
        if not 0 < stride <= cap:
            raise ValueError(
                f"segment_stride={stride} must be positive and within the per-source "
                f"receive cap {cap}"
            )
        self._seg_stride = int(stride)

    def _seg_combine_input(self, input, stride):
        """The expert output a segmented combine sends: world_size * stride rows
        in the dispatch's segment layout, sent from the arena view."""
        rows = self.cfg.world_size * stride
        if input.shape[0] != rows:
            raise ValueError(
                f"a segmented combine takes the segmented expert output: "
                f"{rows} rows (world_size x stride {stride}), got {input.shape[0]}"
            )
        view = self.combine_in_view()
        if input.data_ptr() != view.data_ptr():
            view.copy_(input)
        return view

    # Regions of this rank's arena that peers write during a compact-reserve dispatch: the recv
    # views (the reverse map included).
    # Recv views a peer may write for its next round once this rank's combine replies are out
    # (v2_sdma, compact reserve), while the combine still reads its input.
    _PEER_WRITTEN_VIEWS = (
        "inter_dispatch_out",
        "out_indices",
        "dispatch_out_weights",
        "out_scales",
        "disp_tok_id_to_src_tok_id",
    )

    def _stage_off_peer_written(self, input, copy=True):
        """An input inside a peer-written recv view (an expert run in place on recv_tokens())
        moves to combine_in_view(), which peers never write. Copied on the stream ahead of the
        sends, before any peer can start its next round; copy=False returns the view only, for
        a later launch of the same combine that reads the copy already made."""
        if input.numel() == 0:
            return input
        span = sum((n - 1) * st for n, st in zip(input.shape, input.stride())) + 1
        lo = input.data_ptr()
        hi = lo + span * input.element_size()
        for name in self._PEER_WRITTEN_VIEWS:
            if not self.arena.has(name):
                continue
            base = self.arena.local_ptr(name)
            if lo < base + self.arena.size(name) and base < hi:
                view = self.combine_in_view()[: input.shape[0]]
                if copy:
                    view.copy_(input)
                return view
        return input

    def _seg_words_view(self, key, first, n):
        view = self._views.get(key)
        if view is None:
            ptr = self.arena.local_ptr("send_count") + first * 8
            view = from_gpu_ptr(ptr, (n,), torch.int64)
            self._views[key] = view
        return view

    def segment_error_counts(self):
        """(overflow, mismatch): cumulative counts of each segmented-layout error on
        this rank since the op was built or last reset(), counted per peer and
        round.

        overflow: a segmented round where this rank had more rows for a peer than
        the stride, i.e. it was called with segment_stride below its own token
        count. The rows past the stride were dropped. Only the rank that dropped
        rows counts it; its peers see a short segment and count nothing. mismatch: a
        peer's round, segmented or compact, did not use this rank's mode and stride,
        so rows were read at the wrong offsets. Every rank counts that.

        So the counts, and segment_error_flags(), differ between ranks: reduce them
        across ranks (e.g. an all-reduce max) before acting on them, such as
        falling back to compact, or the ranks diverge in the next round.

        Use this for totals (e.g. a periodic health check that diffs two reads);
        segment_error_flags() answers "anything new since I last looked". Reads
        device memory, so it synchronizes.

        A compact-reserve op (MORI_ASYNCLL_COMPACT_RESERVE) counts mismatches the same
        way: a source whose word is not a reservation of this round."""
        if not (self.cfg.async_ll_segmented or self._reserve_on()):
            return (0, 0)
        first = asyncll_seg_words(self.cfg.world_size)["errors"]
        overflow, mismatch = self._seg_words_view("seg_errors", first, 2).tolist()
        return (int(overflow), int(mismatch))

    def segment_error_flags(self, clear=False):
        """Error bits since the last clear, 0 when none: SEGMENT_ERR_OVERFLOW (1)
        and SEGMENT_ERR_MISMATCH (2), see segment_error_counts(). clear=True
        moves the baseline to now. The device only ever adds to the counters, so
        nothing set while this runs is lost. Synchronizes."""
        counts = self.segment_error_counts()
        base = getattr(self, "_seg_error_base", (0, 0))
        flags = 0
        if counts[0] > base[0]:
            flags |= SEGMENT_ERR_OVERFLOW
        if counts[1] > base[1]:
            flags |= SEGMENT_ERR_MISMATCH
        if clear:
            self._seg_error_base = counts
        return flags

    def _reserve_on(self):
        return bool(getattr(self, "_asyncll_reserve_on", False))

    def _reserve_bases(self):
        """Compact reserve only (tests): device int64 [world_size], where source s's rows
        start in this rank's packed output in the last round; None otherwise."""
        if not self._reserve_on():
            return None
        first = asyncll_reserve_words(self.cfg.world_size)["base"]
        return self._seg_words_view("reserve_bases", first, self.cfg.world_size)

    def segment_counts(self):
        """Device int64 [world_size]: n_s, the rows source s sent this rank in the
        last segmented round (valid rows [s * S, s * S + n_s) of the recv views).
        Meaningful after dispatch_recv() of a segmented round; None on an op
        without the segmented layout."""
        if not self.cfg.async_ll_segmented:
            return None
        first = asyncll_seg_words(self.cfg.world_size)["counts"]
        return self._seg_words_view("seg_counts", first, self.cfg.world_size)

    def _build_internode_kernels(self, cfg) -> KernelSet:
        from mori.jit.v2 import plan_api

        # set_active_qps() swaps the count of whatever spec a bucket picks, so
        # each selectable count is built for every spec.
        specs_by_phase = {
            phase: tuple(
                dict.fromkeys(
                    variant
                    for spec in specs
                    for variant in (
                        spec,
                        *(
                            spec._replace(active_qps=count)
                            for count in self._selectable_active_qps
                        ),
                    )
                )
            )
            for phase, specs in (
                ("dispatch", self._dispatch_specs),
                ("combine", self._combine_specs),
            )
        }
        # Dispatch drains every QP a launch of this op can send on; buckets above
        # the token capacity are never launched, so they do not count.
        num_qp_to_drain = max(
            [
                spec.active_qps
                for row in self._reachable_schedule(cfg)
                for spec in (row.dispatch, row.combine)
            ]
            + list(self._selectable_active_qps)
        )
        shared = {"no_rdma_atomics": bool(getattr(self, "_no_rdma_atomics", False))}
        if shared["no_rdma_atomics"]:
            shared["num_qp_to_drain"] = num_qp_to_drain
        _check_ranks_agree(cfg, **shared)
        plans = {}
        kernels = {"dispatch": {}, "combine": {}}
        for phase, dtype in (
            ("dispatch", cfg.dispatch_dtype),
            ("combine", cfg.combine_dtype),
        ):
            for spec in specs_by_phase[phase]:
                seq = self._INTERNODE_SEQ[phase, spec.family]
                request = self._internode_request(
                    cfg,
                    self._INTERNODE_DTYPE[dtype],
                    spec.block_num,
                    spec.warp_per_block,
                    spec.rdma_block_num,
                    spec.active_qps,
                    num_qp_to_drain,
                )
                group_plans = []
                for pass_name in seq:
                    # Common passes share a plan across families at one geometry.
                    # Only the ordinary combine pass compiles the load-first
                    # gather, so only its key and request carry the flag.
                    load_first = pass_name == "combine" and spec.load_first
                    key = (
                        pass_name,
                        spec.block_num,
                        spec.warp_per_block,
                        spec.rdma_block_num,
                        spec.active_qps,
                        load_first,
                    )
                    if key not in plans:
                        plan = cb.EP_INTERNODE_PLANS[pass_name](
                            **request, combineLoadFirst=load_first
                        )
                        self._plans.append(plan)
                        plan.bind(rdmaBlockNum=spec.rdma_block_num, replayMode=0)
                        plans[key] = plan
                    group_plans.append(plans[key])
                group = plan_api.make_launch_group(group_plans)
                # CombineSync only stages the input and the weights; a zero-copy combine
                # (input already in combine_in_view(), no weight fold) skips it.
                zero_copy = (
                    plan_api.make_launch_group(
                        [
                            plan
                            for name, plan in zip(seq, group_plans)
                            if name != "combinesync"
                        ]
                    )
                    if phase == "combine"
                    else None
                )
                kernels[phase][spec] = self._wrap_internode(phase, group, zero_copy)

        return KernelSet(
            dispatch=kernels["dispatch"],
            combine=kernels["combine"],
            dispatch_replay=None,
            stages_in_kernel=True,
            capabilities=frozenset({"gather", "scales", "internode"}),
        )

    def kernel_config(self, num_tokens, max_tokens=None) -> tuning.ScheduleEntry:
        """Selected HIP configurations for both phases, using this call's tokens.

        This reads the schedule prepared at construction: no table reload,
        compilation or device query. Intra and inter both select from it. On
        gfx125x, a call the low_latency rule sends to LL128 launches the LL128
        kernels instead (except a snapshot call under a push quant type), which
        this does not report. AsyncLL reports active_qps as None; its kernels
        run with resolve_active_qps(cfg). A set_active_qps() override replaces
        both phases' active count.
        """
        schedule = self._schedule
        if self._ll_schedule:
            family = tuning.internode_kernel_family(self.cfg, max_tokens=max_tokens)
            if family == "v2_ll":
                schedule = self._ll_schedule
        selected = tuning.pick_bucket(schedule, num_tokens)
        override = getattr(self, "_active_qps_override", None)
        if override is None:
            return selected
        return selected._replace(
            dispatch=selected.dispatch._replace(active_qps=override),
            combine=selected.combine._replace(active_qps=override),
        )

    def _pick(self, num_tokens, snapshot=False, max_tokens=None):
        split = getattr(self, "_ll128_split", None)
        if (
            split is not None
            and max_tokens is not None
            and max_tokens <= split["max_tok"]
            and not (snapshot and self.cfg.quant_type in _PUSH_QUANT_TYPES)
        ):
            return _LL_SPEC, _LL_SPEC
        if snapshot and self._card is not None:
            raise ValueError(
                "snapshot=True on an op whose push combine folds the rows of each "
                "card: the fold reads the latest dispatch, so a handle cannot outlive the "
                "next one; pass snapshot=False (or, with quant_type none, set "
                "MORI_EP_BF16_PUSH=0)"
            )
        selected = self.kernel_config(num_tokens, max_tokens)
        return selected.dispatch, selected.combine

    def _peak_limit(self, snapshot):
        split = getattr(self, "_ll128_split", None)
        if split is not None and not (
            snapshot and self.cfg.quant_type in _PUSH_QUANT_TYPES
        ):
            return split["max_tok"]
        if getattr(self, "_ll_schedule", ()):
            return self.cfg.internode_auto_ll_max_tokens
        return None

    def _wrap_internode(self, phase, group, zero_copy=None):
        """One ABI crossing for the whole pass sequence.

        Every pass shares the schema and the same filled struct, so the arguments
        are written once and each plan launches against them in order: one ABI
        crossing for the whole sequence instead of one per pass.
        """

        def run(*, input, num_tokens, dest_map, **kwargs):
            # Two of the kernel's arguments are set by dispatch and READ AGAIN by
            # combine, but the base only hands them to dispatch -- combine's
            # signature carries no indices and treats `weights` as a request
            # rather than an input. v1 does not notice because its handle keeps
            # both across the pair; here they have to be remembered explicitly.
            #
            #   tokenIndices  EpCombineAllGeneric dereferences it unconditionally
            #                 (args.tokenIndices[tokenId * topk + laneId]), so a
            #                 null is a fault, not a skipped branch.
            #   weightsBuf    it is a DIFFERENT tensor in each phase, and its
            #                 NULLNESS is the kernel's only gate on the fold. It
            #                 also sets `combXferBytes = hidden + (weights ? wt :
            #                 0)`, but only the combine passes index that, so the
            #                 phases need not agree on null-ness.
            #
            # Dispatch's weightsBuf is the caller's per-input-token weights and is
            # indexed by source token id. Combine's is indexed by RECEIVED token
            # id (`CombineSync` stages `weightsBuf + tokenId * topk` for tokenId in
            # [0, totalRecvTokenNum)), so it must be the weights dispatch just
            # delivered -- the `dispatch_out_weights` region, which is exactly the
            # `dispatch_weights` output v1's callers hand back to `combine()`.
            # Passing the input weights here does not fault: it folds the right
            # number of node slots holding other tokens' weights.
            if phase == "dispatch":
                weights, indices = kwargs.get("weights"), kwargs.get("indices")
                self._internode_has_weights = weights is not None
                # The TENSOR, not just its address: combine dereferences this
                # pointer on a LATER call, and nothing else keeps the caller's
                # indices alive that long.
                self._internode_indices = indices
                weights_ptr = 0 if weights is None else weights.data_ptr()
            elif kwargs.get("want_weights", False):
                # The fold's source is what dispatch delivered, so there is nothing
                # to fold if it delivered none -- and the region still holds the
                # previous round's values, which would be returned as this one's.
                if not getattr(self, "_internode_has_weights", False):
                    raise ValueError(
                        "combine(weights=...) asks for the weight fold, but the "
                        "preceding dispatch carried no weights: the internode "
                        "combine folds the weights dispatch delivered, not the "
                        "argument"
                    )
                weights_ptr = self.arena.local_ptr("dispatch_out_weights")
            else:
                weights_ptr = 0
            held_indices = getattr(self, "_internode_indices", None)
            indices_ptr = 0 if held_indices is None else held_indices.data_ptr()
            if phase == "combine":
                self._note_combine_weights(bool(weights_ptr))

            # Static pointers, rdmaBlockNum and replayMode are already bound.
            args = dict(
                curRankNumToken=num_tokens,
                dispDestTokIdMap=dest_map.data_ptr(),
                tokenIndices=indices_ptr,
                inpTokenBuf=input.data_ptr(),
                weightsBuf=weights_ptr,
                callTag=self._call[0],
                callHandle=self._call[1],
                scalesBuf=(
                    kwargs["scales"].data_ptr()
                    if kwargs.get("scales") is not None
                    else 0
                ),
            )
            if (
                zero_copy is not None
                and weights_ptr == 0
                and input.data_ptr() == self._combine_inp_ptr()
            ):
                zero_copy.launch(_raw_stream(self._device_index), **args)
            else:
                group.launch(_raw_stream(self._device_index), **args)

        return run

    # -- v2_sdma ---------------------------------------------------------------
    #
    # Own kernels (ep_v2sdma_kernel.hpp), plans and arena (v2_sdma_regions) on the
    # internode Request/Args schema. Dispatch: the small, plain or (gfx950) two-queue
    # plan by the round hint. Combine: the pair (send, then a receive bucketed by
    # token count) or the streamed one, by MORI_V2_SDMA_COMBINE and, under auto, the
    # hint; *_fold when weighted.

    def _v2sdma_unsupported(self, cfg) -> tuple[str, ...]:
        """What v2_sdma needs beyond the config's own checks; MORI_V2_SDMA_* are
        checked in _v2sdma_settings, once the ranks have compared them."""
        need = "v2_sdma needs"
        bad = []
        if not self._arch.startswith(("gfx942", "gfx950")):
            bad.append(f"{need} gfx942/gfx950, not {self._arch or 'this GPU'}")
        dtypes = {k: v for k, v in self._INTERNODE_DTYPE.items() if v != "fp4"}
        for leg, leg_dtype in (
            ("dispatch", cfg.dispatch_dtype),
            ("combine", cfg.combine_dtype),
        ):
            if leg_dtype not in dtypes:
                bad.append(
                    f"{need} a {leg} dtype in ({', '.join(dtypes.values())}), "
                    f"not {leg_dtype}"
                )
        if cfg.max_num_inp_token_per_rank > _V2SDMA_MAX_ROWS:
            bad.append(
                f"{need} max_num_inp_token_per_rank of at most {_V2SDMA_MAX_ROWS} "
                f"(rows + 1 fits the count trigger), got {cfg.max_num_inp_token_per_rank}"
            )
        if (cfg.scale_dim * cfg.scale_type_size) % 4:
            bad.append(
                f"{need} a per-token scale row of whole dwords, got "
                f"{cfg.scale_dim * cfg.scale_type_size} B"
            )
        if not _env_enabled("MORI_ENABLE_SDMA"):
            bad.append(
                f"{need} MORI_ENABLE_SDMA=1: cco creates no SDMA queues without it"
            )
        if not 1 <= cfg.combine_warp_num_per_block <= 16:
            bad.append(
                f"{need} combine_warp_num_per_block in [1, 16] (the pair receive's block), "
                f"got {cfg.combine_warp_num_per_block}"
            )
        return tuple(bad)

    @staticmethod
    def _v2sdma_env_int(name, default):
        value = os.environ.get(name, str(default))
        try:
            n = int(value)
        except ValueError:
            n = -1
        if n < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
        return n

    @classmethod
    def _v2sdma_recv_schedule(cls):
        """MORI_V2_SDMA_RECV_BLOCKS="tokens:blocks,...": the pair receive's grid by
        this rank's token count T; the smallest tokens >= T wins, tokens 0 (0:0 if
        unlisted) matches any T, blocks 0 is the receive cap."""
        name = "MORI_V2_SDMA_RECV_BLOCKS"
        raw = os.environ.get(name)
        if raw is None:
            return _V2SDMA_RECV_SCHEDULE
        buckets = {}
        for item in (x.strip() for x in raw.split(",")):
            if not item:
                continue
            try:
                bound, blocks = (int(v) for v in item.split(":"))
            except ValueError:
                bound = blocks = -1
            if bound < 0 or blocks < 0:
                raise ValueError(
                    f"{name} takes 'tokens:blocks' pairs of non-negative integers, "
                    f"got {item!r}"
                )
            if bound in buckets:
                raise ValueError(f"{name} lists the token bound {bound} twice")
            buckets[bound] = blocks
        buckets.setdefault(0, 0)
        return tuple(sorted(buckets.items(), key=lambda b: (b[0] == 0, b[0])))

    @classmethod
    def _v2sdma_options(cls):
        """(combine, stream_blocks, recv_schedule) from the env."""
        combine = os.environ.get("MORI_V2_SDMA_COMBINE", "auto")
        if combine not in _V2SDMA_COMBINES:
            raise ValueError(
                f"MORI_V2_SDMA_COMBINE in {_V2SDMA_COMBINES}, got {combine!r}"
            )
        return (
            combine,
            cls._v2sdma_env_int("MORI_V2_SDMA_STREAM_BLOCKS", 64),
            cls._v2sdma_recv_schedule(),
        )

    @classmethod
    def _v2sdma_rules(cls, cfg, arch) -> _V2SdmaRules:
        """The round-hint thresholds: each one's env variable, else its rule."""
        return _V2SdmaRules(
            **{
                field: cls._v2sdma_env_int(env, rule(cfg, arch))
                for field, (env, rule) in _V2SDMA_RULES.items()
            }
        )

    def _v2sdma_settings(self, cfg):
        """(options, rules), refused alike on every rank. Collective: ranks compare
        the settings kernels are picked and compiled by, and what each refuses."""
        refused = []

        def parse(read):
            try:
                return read()
            except ValueError as e:
                refused.append(str(e))

        options = parse(self._v2sdma_options)
        rules = parse(lambda: self._v2sdma_rules(cfg, self._arch))
        extra = " ".join(os.environ.get("MORI_JIT_EXTRA_FLAGS", "").split())
        owned = sorted(set(_V2SDMA_HOST_MACRO_RE.findall(extra)))
        if owned:
            refused.append(
                f"MORI_JIT_EXTRA_FLAGS sets {', '.join(owned)}, which the op sets "
                "itself: it picks the dispatch's queues per round "
                "(MORI_V2_SDMA_DUAL_MIN), and its combine sends on one queue per peer"
            )
        shared = dict(
            # The value _v2sdma_options takes, valid or not.
            MORI_V2_SDMA_COMBINE=os.environ.get("MORI_V2_SDMA_COMBINE", "auto"),
            **{
                env: None if rules is None else getattr(rules, field)
                for field, (env, _) in _V2SDMA_RULES.items()
            },
            MORI_JIT_EXTRA_FLAGS=extra,
        )
        _check_ranks_agree(
            cfg,
            remedy=f"Set {', '.join(shared)} the same on every rank, and every "
            "MORI_V2_SDMA_* variable to a valid value.",
            refused=tuple(refused),
            **shared,
        )
        if refused:
            raise ValueError("v2_sdma needs valid settings: " + "; ".join(refused))
        return options, rules

    def _v2sdma_recv_cap(self):
        """Half the CUs this process can use: a receive waits for its peers with its
        whole grid resident, which must leave room for another stream's sends."""
        mp = self._multi_processor_count
        usable = _hsa_cu_mask_cus(self._device_index, mp)
        if usable is not None and 0 < usable < mp:
            return max(usable // 2, 1)
        return max(mp // 2, 1)

    def _v2sdma_dev_comm(self, cfg, comm):
        """The device communicator: SDMA queues only, no GDA resources."""
        from mori.cco import cco as _cco

        requirements = _cco.DevCommRequirements()
        requirements.gda_connection_type = _cco.GDA_CONNECTION_NONE
        requirements.gda_signal_count = 0
        requirements.gda_counter_count = 0
        asked = _v2sdma_sdma_queues(
            _gpu.detect_model(), cfg.v2_sdma_own_queue, cfg.v2_sdma_queue_count
        )
        requirements.sdma_queue_count = asked
        handle = comm.create_dev_comm(requirements)
        try:
            if handle.world_size != cfg.world_size:
                raise ValueError(
                    f"EP's world_size ({cfg.world_size}) != CCO's world_size "
                    f"({handle.world_size})"
                )
            if handle.lsa_size != cfg.world_size or handle.lsa_rank != cfg.rank:
                raise ValueError(
                    f"v2_sdma needs every rank in one flat-VA team: CCO reports "
                    f"lsa_size {handle.lsa_size} and lsa_rank {handle.lsa_rank} for "
                    f"rank {cfg.rank} of {cfg.world_size}"
                )
            # Zero queues would make every transfer a no-op and the receiver hang.
            if cfg.world_size > 1 and handle.sdma_num_queue == 0:
                raise ValueError(
                    "v2_sdma but this communicator has no SDMA queues (mori built "
                    "with BUILD_CCO_SDMA=OFF, or no peer reports SDMA capability; "
                    "the log above says which)"
                )
        except BaseException:
            handle.close()
            raise
        if cfg.rank == 0:
            n = handle.sdma_num_queue
            if n != asked:
                logger.warning(
                    "v2_sdma asked for %d SDMA queues per peer, but this "
                    "communicator has %d: the first device communicator on it that "
                    "asked for queues fixed the count for every later one. Build "
                    "this op first or on its own communicator to get its count.",
                    asked,
                    n,
                )
            # Only gfx950 sends on q ^ 1 too; gfx942 keeps each link on one engine.
            if (
                self._arch.startswith("gfx950")
                and n >= 2
                and n % 2 == 0
                and not handle.sdma_paired_engines
            ):
                logger.warning(
                    "v2_sdma: SDMA queues q and q ^ 1 are not on different engines "
                    "on every rank, so large rounds send on one engine per peer"
                )
        return handle

    def _v2sdma_request(self, cfg, leg, block_num=0, warp_per_block=0):
        dtype = cfg.dispatch_dtype if leg == "dispatch" else cfg.combine_dtype
        return dict(
            worldSize=cfg.world_size,
            hiddenDim=cfg.hidden_dim,
            scaleDim=cfg.scale_dim,
            scaleTypeSize=cfg.scale_type_size,
            maxTokenTypeSize=cfg.max_token_type_size,
            maxNumInpTokenPerRank=cfg.max_num_inp_token_per_rank,
            numExpertPerRank=cfg.num_experts_per_rank,
            numExpertPerToken=cfg.num_experts_per_token,
            maxTotalRecvTokens=cfg.max_total_recv_tokens,
            gpuPerNode=cfg.gpu_per_node,
            numQpPerPe=1,
            numQpToDrain=0,
            quantType="none",
            dtype=self._INTERNODE_DTYPE[dtype],
            blockNum=block_num,
            warpPerBlock=warp_per_block,
            mpCount=self._multi_processor_count,
        )

    def _v2sdma_build_kernels(self, cfg) -> KernelSet:
        from mori.jit.v2 import plan_api

        (combine, stream_blocks, recv_schedule), rules = self._v2sdma_settings(cfg)
        self._v2sdma_combine = combine
        self._v2sdma_thresholds = rules
        # gfx950 only (two engines per link), if a round can reach dual_min.
        dual = (
            self._arch.startswith("gfx950")
            and rules.dual_min <= cfg.max_num_inp_token_per_rank
        )
        # The two-queue dispatch takes every round from hint 0.
        small = rules.small_max > 0 and not (dual and rules.dual_min == 0)
        cap = self._v2sdma_recv_cap()
        w = cfg.world_size

        def align(grid):
            grid = max(1, min(grid, self._multi_processor_count))
            return max(grid - grid % w, w)

        def plan(name, leg, replay=0, **geometry):
            p = cb.v2sdma_plan(name)(**self._v2sdma_request(cfg, leg, **geometry))
            stats = getattr(self, "_traffic_stats", None)
            p.bind(rdmaBlockNum=0, replayMode=replay)
            if stats is not None:
                p.bind(trafficStats=stats.device_ptr)
            self._plans.append(p)
            return p

        def group(*plans):
            return plan_api.make_launch_group(list(plans))

        groups = {
            "dispatch": group(plan("dispatch", "dispatch")),
            "replay": group(plan("dispatch", "dispatch", replay=1)),
        }
        # Rounds from dual_min take the two-queue dispatch, replays too.
        if dual:
            groups["dispatch_dual"] = group(plan("dispatch_dual", "dispatch"))
            groups["replay_dual"] = group(plan("dispatch_dual", "dispatch", replay=1))
        # Rounds up to small_max take the small dispatch (few rows a peer, one post).
        if small:
            groups["dispatch_small"] = group(plan("dispatch_small", "dispatch"))
        self._v2sdma_recv_buckets = {}
        desc = []
        for fold in ("", "_fold"):
            if combine in ("pair", "auto"):
                groups["send" + fold] = group(plan("combine_send" + fold, "combine"))
                by_grid, buckets = {}, []
                for bound, blocks in recv_schedule:
                    grid = align(min(blocks or cap, cap))
                    if grid not in by_grid:
                        by_grid[grid] = group(
                            plan(
                                "combine_recv" + fold,
                                "combine",
                                block_num=grid,
                                warp_per_block=cfg.combine_warp_num_per_block,
                            )
                        )
                    buckets.append((bound or None, by_grid[grid]))
                    if not fold:
                        desc.append(f"T<={bound or 'any'}:{grid}")
                self._v2sdma_recv_buckets["recv" + fold] = tuple(buckets)
            if combine in ("stream", "auto"):
                grid = align(min(stream_blocks or 24, cap))
                groups["stream" + fold] = group(
                    plan("combine_stream" + fold, "combine", block_num=grid)
                )
                if not fold:
                    desc.append(f"stream grid {grid}")
        self._v2sdma_groups = groups
        if cfg.rank == 0:
            logger.info(
                "v2_sdma: dispatch small to hint %s, two queues %s; combine=%s%s, "
                "receive grid %s",
                rules.small_max if small else "none",
                f"from hint {rules.dual_min}" if dual else "never",
                combine,
                (
                    f" (streamed from hint {rules.stream_min})"
                    if combine == "auto"
                    else ""
                ),
                ", ".join(desc),
            )
            stale = sorted(k for k in os.environ if k.startswith("MORI_ASYNCLL_"))
            if stale:
                logger.info(
                    "v2_sdma ignores the AsyncLL variables %s", ", ".join(stale)
                )

        dispatch = self._v2sdma_dispatch_fn(
            groups["dispatch"],
            replay=False,
            small=groups.get("dispatch_small"),
            dual=groups.get("dispatch_dual"),
        )
        replay = self._v2sdma_dispatch_fn(
            groups["replay"], replay=True, dual=groups.get("replay_dual")
        )
        comb = self._v2sdma_combine_fn()
        return KernelSet(
            dispatch={spec: dispatch for spec in self._dispatch_specs},
            combine={spec: comb for spec in self._combine_specs},
            dispatch_replay={spec: replay for spec in self._dispatch_specs},
            stages_in_kernel=True,
            paired_rounds=True,
            capabilities=frozenset(
                {"v2_sdma", "gather", "scales", "replay", "recv_cap"}
            ),
        )

    def _v2sdma_take_queue_offset(self, cfg):
        """v2_sdma_own_queue: a queue offset of its own, from AsyncLL's counter so
        the two share no queue while there are enough."""
        self._sdma_queue_offset = 0
        self._holds_sdma_queue_offset = False
        n = self._dev_comm.sdma_num_queue
        step = 2 if n % 2 == 0 else 1
        if cfg.v2_sdma_own_queue and n // step < 2 and cfg.rank == 0:
            logger.warning(
                "v2_sdma_own_queue: this communicator has %d SDMA queue(s) per peer "
                "(fixed by its first device communicator that asked for queues), so the "
                "op shares its queues with the communicator's other ops. Build it "
                "first, give it its own communicator, or set v2_sdma_queue_count.",
                n,
            )
        if cfg.v2_sdma_own_queue and n > 1:
            self._sdma_queue_offset, self._sdma_queue_held = _take_sdma_queue_offset(
                self._device_index, n, step=step, span=(-1, 0, 1) if step == 2 else (0,)
            )
            self._holds_sdma_queue_offset = True

    def _v2sdma_alloc_buffers(self, cfg):
        dev = self.dev
        i32 = dict(dtype=torch.int32, device=dev)
        w, m = cfg.world_size, cfg.max_num_inp_token_per_rank
        topk = cfg.num_experts_per_token
        # Indexed by (token, k): destPe * m + slot, the null entry w * m.
        self.token_dest_map = torch.zeros(m * topk, **i32)
        self._null_flat = w * m
        self.routing_dest_map = torch.full_like(self.token_dest_map, self._null_flat)
        # The count split of a coop round, per peer; zero between rounds.
        self.dest_pe_counter = torch.zeros(w, **i32)
        self.total_recv = torch.zeros(1, **i32)
        self._recv, self._ll_recv = self.total_recv, None
        # [0]: the exit ticket. combine_barrier only for the base's reset().
        self.dispatch_barrier = torch.zeros(w, dtype=torch.uint32, device=dev)
        self.combine_barrier = torch.zeros(1, dtype=torch.uint32, device=dev)
        # The epoch: each dispatch moves it on at its exit.
        self.cross_device_flag = torch.zeros(1, dtype=torch.int64, device=dev)
        self.combine_out = from_gpu_ptr(
            self.arena.local_ptr("inter_combine_out"),
            (m * cfg.hidden_dim,),
            cfg.combine_dtype,
        )
        self.combine_out_weights = from_gpu_ptr(
            self.arena.local_ptr("combine_out_weights"), (m * topk,), torch.float32
        )
        # The fresh-dispatch count and op tag: only the last dispatch's handle replays.
        self._v2sdma_round = 0
        self._v2sdma_token = object()
        self._v2sdma_hint = m
        self._v2sdma_has_weights = False
        arena = self.arena
        offset = arena.offset
        static = dict(
            window=arena.handle,
            offCombineInp=offset("inter_combine_inp"),
            offStaging=offset("inter_staging"),
            offDispatchOut=offset("inter_dispatch_out"),
            offCombineOut=offset("inter_combine_out"),
            # combine_in_view() is a local tensor: no region.
            offDispatchStaging=0,
            offDispatchOutWeights=offset("dispatch_out_weights"),
            offCombineOutWeights=offset("combine_out_weights"),
            offOutIndices=offset("out_indices"),
            offRecvTokenNum=offset("recv_token_num"),
            offDispTokIdToSrcTokId=offset("disp_tok_id_to_src_tok_id"),
            offCrossDeviceBarrier=offset("cross_device_barrier"),
            offOutScales=offset("out_scales") if arena.has("out_scales") else 0,
            offSendCount=offset("send_count"),
            rank=cfg.rank,
            lsaBase=0,
            sdmaQueueOffset=self._sdma_queue_offset,
            destPeTokenCounter=self.dest_pe_counter.data_ptr(),
            totalRecvTokenNum=self.total_recv.data_ptr(),
            dispatchGridBarrier=self.dispatch_barrier.data_ptr(),
            crossDeviceBarrierFlag=self.cross_device_flag.data_ptr(),
            # The host struct: the args embed a ccoDevComm by value.
            devComm=self._dev_comm._dev_comm.host_ptr,
        )
        for plan in self._plans:
            plan.bind(**static)

    def _v2sdma_dispatch_fn(self, launch, replay, small=None, dual=None):
        rules = self._v2sdma_thresholds

        def run(*, input, num_tokens, dest_map, **kwargs):
            weights, indices = kwargs.get("weights"), kwargs.get("indices")
            # Refused on presence alone, which every rank shares, so no peer waits.
            if indices is None:
                raise ValueError(
                    "v2_sdma dispatch needs indices (an empty [0, topk] tensor on a "
                    "rank with no tokens)"
                )
            weights_ptr = 0 if weights is None else weights.data_ptr()
            if weights_ptr == 0 and weights is not None:
                # No tokens here (an empty tensor): still not the no-weights round.
                weights_ptr = self.recv_weights().data_ptr()
            scales = kwargs.get("scales")
            # The hint is rank-uniform, so both ends of a link run the same kernel.
            hint = self._v2sdma_hint
            if dual is not None and hint >= rules.dual_min:
                group = dual
            elif small is not None and hint <= rules.small_max:
                group = small
            else:
                group = launch
            group.launch(
                _raw_stream(self._device_index),
                curRankNumToken=num_tokens,
                dispDestTokIdMap=dest_map.data_ptr(),
                tokenIndices=indices.data_ptr(),
                inpTokenBuf=input.data_ptr(),
                weightsBuf=weights_ptr,
                scalesBuf=0 if scales is None else scales.data_ptr(),
                segStride=self._v2sdma_hint,
                callTag=self._call[0],
                callHandle=self._call[1],
            )
            if not replay:
                self._v2sdma_round += 1
            # With no tokens here there is nothing of this rank's to fold.
            self._v2sdma_has_weights = weights is not None or num_tokens == 0

        return run

    def _v2sdma_combine_fn(self):
        def run(*, input, num_tokens, dest_map, want_weights=False, **_):
            input = self._stage_off_peer_written(input)
            self._note_combine_weights(want_weights)
            fold = "_fold" if want_weights else ""
            args = dict(
                curRankNumToken=num_tokens,
                dispDestTokIdMap=dest_map.data_ptr(),
                tokenIndices=0,  # no combine kernel reads it
                inpTokenBuf=input.data_ptr(),
                weightsBuf=self._v2sdma_fold_source() if want_weights else 0,
                scalesBuf=0,
                segStride=self._v2sdma_hint,
                callTag=self._call[0],
                callHandle=self._call[1],
            )
            stream = _raw_stream(self._device_index)
            combine = self._v2sdma_combine
            if combine == "stream" or (
                combine == "auto"
                and self._v2sdma_hint >= self._v2sdma_thresholds.stream_min
            ):
                self._v2sdma_groups["stream" + fold].launch(stream, **args)
            else:
                self._v2sdma_groups["send" + fold].launch(stream, **args)
                for bound, launch in self._v2sdma_recv_buckets["recv" + fold]:
                    if bound is None or num_tokens <= bound:
                        launch.launch(stream, **args)
                        break
            if want_weights and not self._v2sdma_has_weights:
                # Raised after the launch: the peers wait for this rank's replies.
                self._error_after_launch = (
                    "combine(weights=...) asks for the weight fold, but this rank's "
                    "preceding dispatch carried no weights for its tokens: the "
                    "combine folds the weights dispatch delivered, not the "
                    "argument, so this rank's out_weights are not valid"
                )

        return run

    def _v2sdma_warn_no_hint(self):
        if self.cfg.rank == 0 and not getattr(self, "_v2sdma_warned_no_hint", False):
            self._v2sdma_warned_no_hint = True
            logger.warning(
                "v2_sdma dispatch() without max_num_inp_token_across_ranks hints the "
                "capacity (%d), which picks the copy queues and the combine for the "
                "largest round. Pass the largest token count across ranks, the same "
                "on every rank, to pick them by the round.",
                self.cfg.max_num_inp_token_per_rank,
            )

    def _peak_picks_paths_only(self):
        return self._v2sdma

    def _check_replay_handle(self, routing):
        if not self._v2sdma:
            return
        # A replay reuses the last fresh round's bases and dest map. The tag follows
        # the call sequence, the same on every rank, so all refuse together.
        if (
            getattr(routing, "_v2sdma_round", None)
            != (self._v2sdma_token, self._v2sdma_round)
            or getattr(routing, "disp_dest_tok_id_map", None)
            is not self.routing_dest_map
        ):
            raise ValueError(
                "v2_sdma replays only the routing of the last "
                "dispatch(return_routing=True) on this op since it was built or "
                "reset: pass the handle that dispatch returned (a handle rebuilt "
                "with from_tensors cannot be replayed)"
            )

    def _tag_routing_handle(self, handle):
        if self._v2sdma:
            handle._v2sdma_round = (self._v2sdma_token, self._v2sdma_round)

    def _gate_subject(self):
        return "v2_sdma" if self._v2sdma else super()._gate_subject()

    def _v2sdma_fold_source(self):
        """The delivered weights, copied first: own rows are read during the reduce,
        which a peer's next dispatch into the recv views can overlap."""
        recv = self.recv_weights()
        staged = getattr(self, "_v2sdma_fold_weights", None)
        if staged is None or staged.shape != recv.shape:
            staged = self._v2sdma_fold_weights = torch.empty_like(recv)
        staged.copy_(recv)
        return staged.data_ptr()

    def _v2sdma_word_view(self, name):
        """v2_sdma (tests, diagnostics): device view of one array of v2sdma_words."""
        if not self._v2sdma:
            raise ValueError("_v2sdma_word_view needs v2_sdma=True")
        words = v2sdma_words(self.cfg.world_size)
        key = "v2sdma_word_" + name
        view = self._views.get(key)
        if view is None:
            w = self.cfg.world_size
            ptr = self.arena.local_ptr("send_count") + words[name] * 8
            if name in ("progress", "trigger2", "mark"):
                view = from_gpu_ptr(ptr, (w,), torch.int32)
            elif name == "marktag":
                view = from_gpu_ptr(ptr, (1,), torch.int32)
            else:
                n = {"errors": 2, "counter": 1}.get(name, w)
                view = from_gpu_ptr(ptr, (n,), torch.int64)
            self._views[key] = view
        return view

    def hint_mismatches(self):
        """v2_sdma: rounds since build or reset in which a source's round hint
        (max_num_inp_token_across_ranks, else the capacity) differed from this
        rank's; 0 on other ops. The trigger carries hint % 251, so differences by a
        multiple of 251 are missed; hints on both sides of MORI_V2_SDMA_DUAL_MIN
        (gfx950) or, under auto, MORI_V2_SDMA_STREAM_MIN hang instead. Synchronizes."""
        if not self._v2sdma:
            return 0
        return int(self._v2sdma_word_view("errors")[0].item())

    def _build_kernels(self, cfg, arena) -> KernelSet:
        bad = self._unsupported(cfg)
        if bad:
            return KernelSet(dispatch={}, combine={}, unsupported=bad)

        self._plans = []
        if self._v2sdma:
            return self._v2sdma_build_kernels(cfg)
        if cfg.async_ll:
            return self._build_asyncll_kernels(cfg)
        if cfg.is_internode:
            return self._build_internode_kernels(cfg)

        disp_req, comb_req = self._plan_requests(cfg)
        bound = dict(arena=arena, region_names=_REGIONS)
        # One plan per (block, warp) the schedule can select. Compilation happens
        # here and only here, so _pick never touches the compiler.
        dispatch, combine, replay = {}, {}, {}
        for spec in self._dispatch_specs:
            sized, replayed = [], []
            for cap, blocks in self._dispatch_variants(cfg, spec):
                plan = cb.EpDispatchPlan(
                    **self._variant_request(disp_req, blocks),
                    **bound,
                    block_num=spec.block_num,
                    warp_per_block=self._dispatch_warps(cfg, spec),
                    call_tok_max=cap,
                )
                plan.bind(rank=cfg.rank)
                if self.dispatch_staging is not None:
                    plan.bind(staging_base=self.dispatch_staging)
                self._plans.append(plan)
                sized.append((cap, plan, self._card is not None and not blocks))
                # Built eagerly, so a first replay inside a graph capture compiles nothing.
                if not self._is1250:
                    plan = cb.EpDispatchPlan(
                        **disp_req,
                        **bound,
                        block_num=spec.block_num,
                        warp_per_block=self._dispatch_warps(cfg, spec),
                        call_tok_max=cap,
                        replay=True,
                    )
                    plan.bind(rank=cfg.rank)
                    self._plans.append(plan)
                    replayed.append((cap, plan, False))
            dispatch[spec] = self._wrap_dispatch(sized)
            if replayed:
                replay[spec] = self._wrap_dispatch(replayed)
        for spec in self._combine_specs:
            plan = cb.EpCombinePlan(
                **comb_req,
                **bound,
                block_num=spec.block_num,
                warp_per_block=spec.warp_per_block,
            )
            plan.bind(rank=cfg.rank)
            self._plans.append(plan)
            combine[spec] = self._wrap_combine(plan)
        push = {}
        for spec in self._push_specs:
            plan = cb.EpCombinePlan(
                **comb_req,
                **self._push_card(),
                **bound,
                combine_bf16_push=True,
                block_num=spec.block_num,
                warp_per_block=spec.warp_per_block,
            )
            plan.bind(rank=cfg.rank)
            self._plans.append(plan)
            push[spec] = self._wrap_combine(plan)
        if push:
            combine = {
                spec: self._pull_or_push(run, push) for spec, run in combine.items()
            }
        ll = self._ll128_requests(cfg)
        if ll is not None:
            ll_bound = dict(arena=arena, region_names=self._ll128_split["region_names"])
            plan = cb.EpDispatchPlan(**ll[0], **ll_bound)
            plan.bind(rank=cfg.rank)
            if self.dispatch_staging is not None:
                plan.bind(staging_base=self.dispatch_staging)
            self._plans.append(plan)
            n = self._ll128_split["max_tok"]
            dispatch[_LL_SPEC] = self._wrap_dispatch([(n, plan, False)], ll=True)
            plan = cb.EpCombinePlan(**ll[1], **ll_bound)
            plan.bind(rank=cfg.rank)
            self._plans.append(plan)
            combine[_LL_SPEC] = self._wrap_combine(plan, ll=True)
        stats = getattr(self, "_traffic_stats", None)
        if stats is not None:
            for plan in self._plans:
                plan.bind(traffic_stats=stats.device_ptr)

        return KernelSet(
            dispatch=dispatch,
            combine=combine,
            dispatch_replay=replay or None,  # gfx125x has no replay body
            **self._local_kernels(cfg),
            # The combine kernel stages into out_tok itself (and skips the copy
            # when the caller already wrote there), so the op must not do it.
            stages_in_kernel=True,
            capabilities=frozenset(
                {"gather", "scales"}
                | ({"scatter"} if cfg.is_scatter else set())
                | ({"quant"} if cfg.quant_type != "none" else set())
                | (set() if self._is1250 else {"recv_cap"})
                | ({"replay"} if replay else set())
            ),
        )

    @staticmethod
    def _local_refusal(cfg, *names):
        """Why the local plans `names` cannot be built for cfg, or None. Asks the
        plans themselves (describe() runs EpLocalCfgIsValid and compiles nothing),
        so the limits live in C++ only. The shape is what _local_kernels builds;
        the grid and recv size do not bear on validity here."""
        shape = dict(
            world_size=cfg.world_size,
            max_tok_per_rank=cfg.max_num_inp_token_per_rank,
            num_expert_per_rank=cfg.num_experts_per_rank,
            num_expert_per_token=cfg.num_experts_per_token,
            max_recv=0,
            block_num=1,
            warp_per_block=8,
        )
        for name in names:
            rows = {}
            if name != "ep_local_expert_count":
                rows = dict(hidden_dim=cfg.hidden_dim, dtype=cfg.dispatch_dtype)
            try:
                cb.local_plan(name).describe(**shape, **rows)
            except RuntimeError as e:
                return str(e)
        return None

    def _local_kernels(self, cfg):
        """local_expert_count and the StdMoE converts: gfx942/gfx950 intranode."""
        if self._is1250 or cb.local_plan("ep_local_expert_count") is None:
            return {}
        # Past the local kernels' limits the op serves dispatch and combine only.
        if self._local_refusal(cfg, "ep_local_expert_count"):
            return {}
        self._alloc_local_buffers(cfg)
        arena = self.arena
        shape = dict(
            world_size=cfg.world_size,
            max_tok_per_rank=cfg.max_num_inp_token_per_rank,
            num_expert_per_rank=cfg.num_experts_per_rank,
            num_expert_per_token=cfg.num_experts_per_token,
            max_recv=self._recv_cap,
        )

        def plan(name, block_num, warp_per_block, **kw):
            p = cb.local_plan(name)(
                **shape, **kw, block_num=block_num, warp_per_block=warp_per_block
            )
            p.bind(rank=cfg.rank, out_idx=arena.local_ptr("out_idx"))
            self._plans.append(p)
            return p

        def stream():
            return torch.cuda.current_stream().cuda_stream

        count = plan(
            "ep_local_expert_count", cfg.dispatch_block_num, cfg.warp_num_per_block
        )

        def local_expert_count(*, total_recv, out):
            count.launch(
                stream=stream(),
                total_recv=total_recv.data_ptr(),
                expert_count=out.data_ptr(),
            )

        kernels = dict(local_expert_count=local_expert_count)
        if not cfg.enable_std_moe:
            return kernels
        # Latency-bound local row copies: two 8-warp blocks a CU, not the comm grids.
        conv = (2 * self._multi_processor_count, 8)
        tok = dict(hidden_dim=cfg.hidden_dim, dtype=cfg.dispatch_dtype)
        packed = dict(
            packed_x=self.packed_x.data_ptr(), slot_map=self.slot_map.data_ptr()
        )
        disp = plan("ep_convert_dispatch", *conv, **tok)
        disp.bind(
            expert_count=self.packed_count.data_ptr(),
            disp_out=arena.local_ptr("disp_out"),
            recv_to_src=arena.local_ptr("recv_to_src_token"),
            packed_src=self.packed_src.data_ptr(),
            **packed,
        )
        comb = plan("ep_convert_combine", *conv, **tok)
        comb.bind(
            out_wts=arena.local_ptr("out_wts"),
            out_tok=arena.local_ptr("out_tok"),
            **packed,
        )

        def convert_dispatch(*, total_recv):
            disp.launch(stream=stream(), total_recv=total_recv.data_ptr())

        def convert_combine(*, total_recv):
            comb.launch(stream=stream(), total_recv=total_recv.data_ptr())

        kernels.update(
            convert_dispatch=convert_dispatch, convert_combine=convert_combine
        )
        return kernels

    def reset(self):
        super().reset()
        self._recv.zero_()
        if self._ll_recv is not None:
            self._ll_recv.zero_()
        # The arena zero above also cleared the segment error counters, so the
        # segment_error_flags() baseline restarts with them.
        self._seg_error_base = (0, 0)
        # ... and the bases a v2_sdma replay would reuse: none before a fresh dispatch.
        if self._v2sdma:
            self._v2sdma_round += 1

    def _close_backend(self):
        for plan in getattr(self, "_plans", ()):
            plan.close()
        # After the plans: they carry staging_base by value, so nothing may still be
        # able to launch when the tensor behind it goes.
        self.dispatch_staging = None
        # After the plans: they embed the ccoDevComm by value and their kernels
        # dereference its QPs. The static args cache the host struct's address, so
        # it goes too -- nothing may re-read it once the handle is gone.
        dev_comm = getattr(self, "_dev_comm", None)
        if dev_comm is not None:
            self._dev_comm = None
            self._internode_static_cache = None
            dev_comm.close()
        if getattr(self, "_holds_sdma_queue_offset", False):
            self._holds_sdma_queue_offset = False
            _give_back_sdma_queue_offset(self._device_index, self._sdma_queue_held)

    # -- views (same contract as the FlyDSL backend) -----------------------

    # Region names for the two arena layouts. The views below are one contract
    # over both, so the only thing that varies is which name each maps to.
    _VIEW_REGION = {
        "disp_out": ("disp_out", "inter_dispatch_out"),
        "out_tok": ("out_tok", "inter_combine_inp"),
        "out_wts": ("out_wts", "dispatch_out_weights"),
        "out_idx": ("out_idx", "out_indices"),
        "out_scales": ("out_scales", "out_scales"),
        "recv_to_src_token": ("recv_to_src_token", "disp_tok_id_to_src_tok_id"),
    }

    # AsyncLL overrides where it differs from the internode layout. Only one
    # region does: the combine input needs to be somewhere peers never write.
    # See asyncll_regions.
    _ASYNCLL_VIEW_REGION = {"out_tok": "inter_dispatch_staging"}

    def _region(self, name):
        intranode, internode = self._VIEW_REGION[name]
        # AsyncLL's arena is the internode one with different extents, so it uses
        # the internode names even on a single node; so does v2_sdma's, whose
        # combine input is a local tensor (combine_in_view()).
        if self.cfg.async_ll:
            return self._ASYNCLL_VIEW_REGION.get(name, internode)
        if self.cfg.is_internode or self._v2sdma:
            return internode
        return intranode

    def _recv_region(self, name):
        if self._ll_last:
            return "ll_" + name, self._ll_recv_cap
        return self._region(name), self._recv_cap

    def _seg_view(self, key, region, offset, cols, dtype, per_source=None):
        """Rows [0, world_size * stride) of a segmented field block of
        per_source rows per source (default max_num_inp_token_per_rank)."""
        view = self._views.get(key)
        if view is None:
            per_source = per_source or self.cfg.max_num_inp_token_per_rank
            rows = self.cfg.world_size * per_source
            ptr = self.arena.local_ptr(region) + offset
            view = from_gpu_ptr(ptr, (rows, cols), dtype)
            self._views[key] = view
        return view[: self.cfg.world_size * self._seg_stride]

    def recv_tokens(self):
        if self._seg_stride:
            offset, cols = self._seg_layout["hidden"], self.cfg.hidden_dim
            dtype = self.cfg.dispatch_dtype
            return self._seg_view(
                "seg_tokens", "inter_dispatch_inp", offset, cols, dtype
            )
        key = "ll_recv_tokens" if self._ll_last else "recv_tokens"
        view = self._views.get(key)
        if view is not None:
            return view
        # fp4 packs 2 e2m1 per element of the torch dtype -> last dim is hidden/2.
        cols = self.cfg.hidden_dim // 2 if self.cfg.is_fp4 else self.cfg.hidden_dim
        region, rows = self._recv_region("disp_out")
        view = from_gpu_ptr(
            self.arena.local_ptr(region), (rows, cols), self.cfg.dispatch_dtype
        )
        self._views[key] = view
        return view

    def _combine_inp_ptr(self):
        ptr = getattr(self, "_combine_inp_addr", None)
        if ptr is None:
            ptr = self._combine_inp_addr = (
                self.combine_in_view().data_ptr()
                if self._v2sdma
                else self.arena.local_ptr(self._region("out_tok"))
            )
        return ptr

    def combine_in_view(self):
        if self._seg_stride:
            cols, dtype = self.cfg.hidden_dim, self.cfg.combine_dtype
            # inter_dispatch_staging holds effective_max_recv_per_rank rows per
            # source, the same as on a compact op (internode_regions.py).
            return self._seg_view(
                "seg_combine_in",
                "inter_dispatch_staging",
                0,
                cols,
                dtype,
                per_source=self.cfg.effective_max_recv_per_rank,
            )
        view = self._views.get("combine_in")
        if view is None:
            shape = (self._recv_cap, self.cfg.hidden_dim)
            if self._v2sdma:
                # Peers never write it, so it is a local tensor, taken on first use.
                view = torch.empty(shape, dtype=self.cfg.combine_dtype, device=self.dev)
            else:
                view = from_gpu_ptr(
                    self.arena.local_ptr(self._region("out_tok")),
                    shape,
                    self.cfg.combine_dtype,
                )
            self._views["combine_in"] = view
        return view

    def recv_weights(self):
        if self._seg_stride:
            offset, topk = self._seg_layout["weight"], self.cfg.num_experts_per_token
            region = "inter_dispatch_inp"
            return self._seg_view("seg_weights", region, offset, topk, torch.float32)
        key = "ll_recv_weights" if self._ll_last else "recv_weights"
        view = self._views.get(key)
        if view is None:
            region, rows = self._recv_region("out_wts")
            view = from_gpu_ptr(
                self.arena.local_ptr(region),
                (rows, self.cfg.num_experts_per_token),
                torch.float32,
            )
            self._views[key] = view
        return view

    def recv_indices(self):
        if self._seg_stride:
            offset, topk = self._seg_layout["index"], self.cfg.num_experts_per_token
            region = "inter_dispatch_inp"
            return self._seg_view("seg_indices", region, offset, topk, torch.int32)
        key = "ll_recv_indices" if self._ll_last else "recv_indices"
        view = self._views.get(key)
        if view is None:
            region, rows = self._recv_region("out_idx")
            view = from_gpu_ptr(
                self.arena.local_ptr(region),
                (rows, self.cfg.num_experts_per_token),
                torch.int32,
            )
            self._views[key] = view
        return view

    def recv_scales(self):
        """The forwarded scale rows, or None when the transport is off -- the same
        answer FlyDSL gives, and the same (recv_cap, dwords) int32 view, so a caller
        cannot tell the backends apart.

        The rows sit scale_stride_bytes() apart -- 128 B-padded on the intranode
        path, packed on the internode one. Anything reading the region by pointer
        needs that pitch, not this shape.
        """
        n_i32 = self._scale_i32(self.cfg)
        if not n_i32:
            return None
        if self._seg_stride:
            # Packed rows, a whole number of dwords (the segmented gate checks).
            offset = self._seg_layout["scale"]
            region = "inter_dispatch_inp"
            return self._seg_view("seg_scales", region, offset, n_i32, torch.int32)
        key = "ll_recv_scales" if self._ll_last else "recv_scales"
        view = self._views.get(key)
        if view is not None:
            return view
        stride_i32 = self.scale_stride_bytes() // 4
        region, n = self._recv_region("out_scales")
        rows = from_gpu_ptr(
            self.arena.local_ptr(region),
            (n, stride_i32),
            torch.int32,
        )
        view = rows[:, :n_i32]
        self._views[key] = view
        return view

    # -- ops ---------------------------------------------------------------

    def set_active_qps(self, active_qps):
        """Override the active QP count of every bucket, both phases, for the
        launches that follow; None goes back to what each bucket resolved.

        Only counts listed in cfg.active_qp_counts can be selected -- they are
        the ones compiled for every bucket geometry. Rank-local: ranks, and the
        dispatch and combine of one pair, may use different counts, because a
        combine's barrier contribution does not depend on it (see
        kCombineBarrierMarkerTotal). An atomic-free op also needs every rank to
        agree on its drained count -- the largest count any reachable bucket or
        active_qp_counts names -- which its dispatch pieces and barrier slots
        follow; that is fixed when the op is built. A captured graph keeps the
        plans it was captured with.
        """
        if not self.cfg.is_internode:
            raise ValueError("active_qps requires the internode HIP backend")
        if active_qps is not None and (
            type(active_qps) is not int or active_qps not in self._selectable_active_qps
        ):
            raise ValueError(
                f"active_qps={active_qps!r} was not compiled; selectable counts "
                f"are active_qp_counts={self._selectable_active_qps}"
            )
        self._active_qps_override = active_qps

    # -- kernel adapters: the ctypes plan -> the base's named convention --

    def _dispatch_caps(self, cfg, spec):
        cap = int(cfg.max_num_inp_token_per_rank)
        if (
            not self._is1250
            or not cfg.schedule
            or cfg.world_size < 16
            or (self._ll128_geom is not None and "dispatch" in self._ll128_geom)
        ):
            return [cap]
        caps = {
            cap if row.max_tokens is None else min(int(row.max_tokens), cap)
            for row in self._schedule
            if row.dispatch == spec
        }
        if not caps or self._schedule[-1].dispatch == spec:
            caps.add(cap)
        return sorted(caps)

    def _dispatch_variants(self, cfg, spec):
        caps = self._dispatch_caps(cfg, spec)
        card = self._card or {}
        blocks = card.get("pull_blocks", 0)
        edge = card.get("pull_launch_max", 0) if blocks else 0
        if edge <= 0:
            return [(cap, blocks) for cap in caps]
        small = [(cap, 0) for cap in caps if cap <= edge]
        big = [cap for cap in caps if cap > edge]
        if big and (not small or small[-1][0] < edge):
            small.append((edge, 0))
        return small + [(cap, blocks) for cap in big]

    @staticmethod
    def _variant_request(req, blocks):
        out = {k: v for k, v in req.items() if k != "card_pull_blocks"}
        if blocks:
            out["card_pull_blocks"] = blocks
        elif req.get("card_pull_blocks"):
            out["card_fwd_mark"] = True
        return out

    def _wrap_dispatch(self, sized, ll=False):
        def run(
            *,
            input,
            indices,
            weights,
            scales,
            dest_map,
            num_tokens,
        ):
            plan, pull = next(
                ((p, two) for c, p, two in sized if num_tokens <= c), (None, False)
            )
            if plan is None:
                raise ValueError(
                    f"dispatch of {num_tokens} tokens is past this variant's largest "
                    f"call size {sized[-1][0]}"
                )
            count = self._ll_recv if ll else self._recv
            stream = torch.cuda.current_stream().cuda_stream
            args = dict(
                token_indices=indices,
                inp_token_buf=input,
                weights_buf=weights,
                scales_buf=scales,
                disp_dest_tok_id_map=dest_map,
                dest_pe_token_counter=self.dest_pe_counter,
                total_recv_token_num=count,
                grid_barrier=self.dispatch_barrier,
                num_tokens=num_tokens,
                call_tag=self._call[0],
                call_handle=self._call[1],
            )
            if pull:
                plan.launch(stream=stream, card_pull=0, **args)
                plan.launch(stream=stream, card_pull=1, **args)
            else:
                plan.launch(stream=stream, **args)
            self.total_recv = count
            self._ll_last = ll

        return run

    def _wrap_combine(self, plan, ll=False):
        push = self._is1250 and self.cfg.quant_type in _PUSH_QUANT_TYPES
        src_ptr = self.arena.local_ptr(
            "ll_recv_to_src_token" if ll else "recv_to_src_token"
        )
        idx_ptr = self.arena.local_ptr("ll_out_idx" if ll else "out_idx")
        clears = ll or self._ll128_geom is not None

        def run(
            *,
            input,
            dest_map,
            total_recv,
            num_tokens,
            want_weights=False,
            recv_to_src=None,
            recv_idx=None,
            pair_size=0,
        ):
            if want_weights and push:
                raise NotImplementedError(
                    f"quant_type={self.cfg.quant_type!r} folds no weights; call combine "
                    "with weights=None"
                )
            own = total_recv is self._recv or total_recv is self._ll_recv
            if clears and not own:
                total_recv = total_recv.clone()
            # A scatter row always has the weights in it.
            self._note_combine_weights(want_weights or self.cfg.is_scatter)
            plan.launch(
                stream=torch.cuda.current_stream().cuda_stream,
                inp_token_buf=input,
                out_token_buf=self.combine_out,
                # Null == "skip the weight fold" (the kernel's only gate on it).
                out_weights_buf=self.combine_out_weights if want_weights else None,
                disp_dest_tok_id_map=dest_map,
                dest_pe_token_counter=self.dest_pe_counter,
                total_recv_token_num=total_recv,
                grid_barrier=self.combine_barrier,
                xdb_flag=self.cross_device_flag,
                combine_barrier_fan=self.combine_barrier_fan,  # None on non-gfx1250 -> 0
                recv_to_src=src_ptr if recv_to_src is None else recv_to_src.data_ptr(),
                recv_idx=idx_ptr if recv_idx is None else recv_idx.data_ptr(),
                num_tokens=num_tokens,
                pair_size=pair_size,
                call_tag=self._call[0],
                call_handle=self._call[1],
            )

        return run

    def pair_combine_rows(self, pair_size: int) -> int:
        cfg = self.cfg
        geom = self._ll128_split or self._ll128_geom
        if (
            geom is None
            or "dispatch" not in geom
            or cfg.quant_type != "none"
            or pair_size < 2
            or cfg.world_size % pair_size
        ):
            return 0
        # The landing rows are split evenly over the pair, so round down to a multiple.
        return geom["max_tok"] // pair_size * pair_size

    def _pull_or_push(self, pull, push):
        routes = tuple(
            (mx, push[tuning.KernelConfig("intra", b, w)])
            for mx, b, w in self._bf16_push
        )
        marks = ()
        in_view = None
        if self._card is not None:
            n = self.cfg.effective_max_recv
            base = self.arena.local_ptr("fwd_map")
            rev = (4 * n + 64 + 127) // 128 * 128
            marks = tuple(
                from_gpu_ptr(base + off, (n,), torch.int32) for off in (0, rev)
            )
        else:
            in_view = self.arena.local_ptr(self._region("out_tok"))

        def run(
            *,
            input,
            dest_map,
            total_recv,
            num_tokens,
            want_weights=False,
            recv_to_src=None,
            recv_idx=None,
        ):
            if (
                want_weights
                or total_recv is not self._recv
                or input.data_ptr() == in_view
            ):
                if marks and total_recv is not self._recv:
                    raise NotImplementedError(
                        "the bf16 push combine of this op folds the rows of each card "
                        "from the latest dispatch, so a snapshot handle cannot be "
                        "combined after it; pass snapshot=False, or set "
                        "MORI_EP_BF16_PUSH=0"
                    )
                for m in marks:
                    m.zero_()
                return pull(
                    input=input,
                    dest_map=dest_map,
                    total_recv=total_recv,
                    num_tokens=num_tokens,
                    want_weights=want_weights,
                    recv_to_src=recv_to_src,
                    recv_idx=recv_idx,
                )
            return tuning.pick_bucket(routes, num_tokens)[1](
                input=input,
                dest_map=dest_map,
                total_recv=total_recv,
                num_tokens=num_tokens,
            )

        return run

    def push_landing(self):
        if not self._is1250 or (
            self.cfg.quant_type not in _PUSH_QUANT_TYPES and not self._push_specs
        ):
            raise ValueError(
                f"no landing rows: quant_type {self.cfg.quant_type!r} is not a push one"
            )
        view = self._views.get("push_landing")
        if view is None:
            info = next((i for i in self._comb_infos if "pushLandRows" in i), None)
            if info is None:
                raise RuntimeError(
                    f"no landing rows: none of this op's {len(self._comb_infos)} "
                    "combine plans reports a push landing (info['pushLandRows'])"
                )
            view = from_gpu_ptr(
                self.arena.local_ptr("out_tok") + info["pushLandOff"],
                (info["pushLandRows"], info["pushWireBytes"]),
                torch.uint8,
            )
            self._views["push_landing"] = view
        return view
