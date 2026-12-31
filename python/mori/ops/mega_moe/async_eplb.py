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
"""Kernel-initiated zero-staging direct HIP IPC Async SDMA EPLB for ``MegaMoeOp``.

Implements an asynchronous, CUDA-Graph-safe GPU FSM (``IDLE=0 -> COPYING=1 -> IDLE=0``):

* **Zero staging VRAM**: :meth:`AsyncExpertMigrator.register_layer` exchanges 64-byte
  HIP IPC handles across peers through a symmetric metadata buffer (``704 B`` per rank,
  which also hosts the 64-byte ``drain_ack`` handshake slot).
* **Direct SDMA weight copy**: ``cco.Sdma.put_ptr`` writes source weight tensors directly
  into destination live weight slots on a dedicated SDMA queue (default ``queue_id=2``,
  isolated from ``MegaMoeOp`` dispatch/combine queues ``0`` and ``1``).
* **Two execution modes** sharing one 1-WG kernel:
  - Fused forward mode (``MegaMoeOp(..., route=rs)`` with ``post_step=False``): runs
    LPLB ``route_state_update``, SDMA commit/publish, deterministic 4-gate election
    (direct replication + Pass 3B recycle-swap), and ``drain_ack``-gated direct SDMA
    submission in one launch.
  - Post-step mode (``RouteState(..., post_step=True)`` + :meth:`step_layer`): keeps
    Decode CUDA Graphs free of migrator kernels and advances ``k`` layers per step
    outside the graph.

Note on communicator queue freezing:
    CCO fixes ``sdma_num_queue`` on the first ``comm.create_dev_comm`` call that requests
    SDMA queues. Construct :class:`AsyncExpertMigrator` BEFORE :class:`MegaMoeOp` (which
    requests ``sdma_queue_count = 2``).
"""

import ctypes
import functools
import struct
from typing import Sequence

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
import torch
from flydsl._mlir.dialects import rocdl
from flydsl.expr import range_constexpr
from flydsl.expr import const_expr
from flydsl.expr.typing import T

from mori.cco import CCODevCommRequirements, GDA_CONNECTION_NONE
from mori.tensor_utils import from_gpu_ptr

from ._vendor import comm_ops
from ._vendor.tensor_shim import _run_compiled, ptr_buf_tensor
from .device import memrealtime
from .route_state import (
    LPLB_ALGO_AUTO,
    LPLB_ALGO_DECODE,
    LPLB_ALGO_OFF,
    LPLB_ALGO_PREFILL,
    ROUTE_LUT_SLOTS,
    RS_HDR_LAST_ALGO,
    RS_HDR_LAST_SBM_Q4,
    LplbPolicy,
    RouteState,
    decode_cost_q4,
    fast_eplb_lds_ints,
    fast_eplb_resolve_id,
    fast_eplb_update_device,
    make_route_state,
)
from .small import peer_ptrs

MIG_IDLE = 0
MIG_COPYING = 1

# Per-layer FSM state int32[8]:
MIG_STATE_WORDS = 8
MIG_F_STATE = 0
MIG_F_HOT_LOGICAL = 1
MIG_F_SRC_RANK = 2
MIG_F_SRC_SLOT = 3
MIG_F_DST_RANK = 4
MIG_F_VICTIM_SLOT = 5
MIG_F_COMMIT_STEP = 6
MIG_F_SEQ = 7

# Telemetry int64[8] (100 MHz memrealtime ticks = 10 ns/tick):
TEL_WORDS = 8
TEL_ELECT_CALLS = 0
TEL_ELECT_TICKS = 1
TEL_ELECTIONS_OK = 2
TEL_SUBMIT_ACTIVE = 3
TEL_SUBMIT_TICKS = 4
TEL_COMMIT_ACTIVE = 5
TEL_COMMIT_WAIT_TICKS = 6
TEL_SWAPS = 7

# Device-resident EPLB policy config int32[16] (hot-swappable via set_policy()):
CFG_WORDS = 16
CFG_MIN_RATIO_NUM = 0
CFG_MIN_RATIO_DEN = 1
CFG_COMMIT_DELAY = 2
CFG_SKEW_NUM = 3
CFG_SKEW_DEN = 4
CFG_MIN_SKEW_STREAK = 5
CFG_MIN_TOTAL_EMA = 6
CFG_COOLDOWN_STEPS = 7
CFG_ELECT_INTERVAL = 8
CFG_MAX_INFLIGHT = 9

_HIP_IPC_HANDLE_BYTES = 64
_IPC_META_REC_BYTES = 80  # 64B hipIpcMemHandle_t + 8B offset + 8B stride
_MAX_REGIONS = 8
_IPC_META_BYTES = _MAX_REGIONS * _IPC_META_REC_BYTES + 64  # +64B drain_ack slot
_DRAIN_ACK_OFFSET = _MAX_REGIONS * _IPC_META_REC_BYTES
_HIP_LIB = None


class _HipIpcMemHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_ubyte * _HIP_IPC_HANDLE_BYTES)]


def _get_hip_lib():
    """Reuse mori's already-loaded libamdhip64 handle."""
    global _HIP_LIB
    if _HIP_LIB is None:
        from ...jit.hip_driver import _get_hip_lib as _load_hip_lib

        lib = _load_hip_lib()
        lib.hipMemGetAddressRange.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_void_p,
        ]
        lib.hipMemGetAddressRange.restype = ctypes.c_int
        lib.hipIpcGetMemHandle.argtypes = [
            ctypes.POINTER(_HipIpcMemHandle),
            ctypes.c_void_p,
        ]
        lib.hipIpcGetMemHandle.restype = ctypes.c_int
        lib.hipIpcOpenMemHandle.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            _HipIpcMemHandle,
            ctypes.c_uint,
        ]
        lib.hipIpcOpenMemHandle.restype = ctypes.c_int
        lib.hipIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
        lib.hipIpcCloseMemHandle.restype = ctypes.c_int
        _HIP_LIB = lib
    return _HIP_LIB


def _hip_ipc_export(ptr: int) -> tuple[bytes, int]:
    lib = _get_hip_lib()
    base = ctypes.c_void_p()
    size = ctypes.c_size_t()
    rc = lib.hipMemGetAddressRange(
        ctypes.byref(base), ctypes.byref(size), ctypes.c_void_p(ptr)
    )
    if rc != 0:
        raise RuntimeError(f"hipMemGetAddressRange failed with hipError={rc}")
    h = _HipIpcMemHandle()
    rc = lib.hipIpcGetMemHandle(ctypes.byref(h), base)
    if rc != 0:
        raise RuntimeError(f"hipIpcGetMemHandle failed with hipError={rc}")
    return bytes(h.reserved), int(ptr) - int(base.value)


def _hip_ipc_open(handle_bytes: bytes) -> int:
    lib = _get_hip_lib()
    h = _HipIpcMemHandle()
    ctypes.memmove(ctypes.byref(h), handle_bytes, _HIP_IPC_HANDLE_BYTES)
    pbase = ctypes.c_void_p()
    rc = lib.hipIpcOpenMemHandle(ctypes.byref(pbase), h, 1)
    if rc != 0:
        raise RuntimeError(f"hipIpcOpenMemHandle failed with hipError={rc}")
    return int(pbase.value)


def _hip_ipc_close(base_va: int) -> None:
    _get_hip_lib().hipIpcCloseMemHandle(ctypes.c_void_p(base_va))


# ---------------------------------------------------------------------------
# FlyDSL device helpers for the 1-WG fused LPLB + Async SDMA EPLB kernel
# ---------------------------------------------------------------------------


def _lds_load_i64(byte_addr_i32):
    lo = fx.Int32(comm_ops.load_i32_lds(byte_addr_i32))
    hi = fx.Int32(comm_ops.load_i32_lds(byte_addr_i32 + fx.Int32(4)))
    return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def _lds_store_i64(byte_addr_i32, val_i64):
    lo = fx.Int32(val_i64 & fx.Int64(0xFFFFFFFF))
    hi = fx.Int32(val_i64 >> fx.Int64(32))
    comm_ops.store_i32_lds(byte_addr_i32, lo)
    comm_ops.store_i32_lds(byte_addr_i32 + fx.Int32(4), hi)


def _lds_load_i32(byte_addr_i32):
    return fx.Int32(comm_ops.load_i32_lds(byte_addr_i32))


def _lds_store_i32(byte_addr_i32, val_i32):
    comm_ops.store_i32_lds(byte_addr_i32, val_i32)


def _bperm_i32(val_i32, src_lane_i32):
    return fx.Int32(
        rocdl.ds_bpermute(
            T.i32, (src_lane_i32 << fx.Int32(2)).ir_value(), val_i32.ir_value()
        )
    )


def _bperm_i64(val_i64, src_lane_i32):
    lo = fx.Int32(val_i64 & fx.Int64(0xFFFFFFFF))
    hi = fx.Int32(val_i64 >> fx.Int64(32))
    lo_o = _bperm_i32(lo, src_lane_i32)
    hi_o = _bperm_i32(hi, src_lane_i32)
    return (fx.Int64(hi_o) << fx.Int64(32)) | (fx.Int64(lo_o) & fx.Int64(0xFFFFFFFF))


def _wave_inclusive_scan_i32(val, lane):
    x = val
    for off in (1, 2, 4, 8, 16, 32):
        has_prev = lane >= fx.Int32(off)
        src = has_prev.select(lane - fx.Int32(off), fx.Int32(0))
        prev = _bperm_i32(x, src)
        x = has_prev.select(x + prev, x)
    return x


@comm_ops.traced
def _wg_reduce_best(
    vals: tuple,
    better_fn,
    *,
    lane,
    wave_id,
    lds_scratch_i32,
    num_waves: int,
):
    """256-thread deterministic workgroup reduction over a tuple of ``fx.Int32`` fields.

    ``better_fn(cand, cur)`` returns a boolean IR value indicating whether ``cand`` beats ``cur``.
    All threads return the identical winning tuple after the cross-wave barrier.
    """
    n_f = len(vals)
    cur = list(vals)
    for d in range_constexpr(6):
        partner = lane ^ fx.Int32(1 << (5 - d))
        cand = [_bperm_i32(v, partner) for v in cur]
        take = better_fn(cand, cur)
        cur = [take.select(c, o) for c, o in zip(cand, cur)]
    if lane == fx.Int32(0):
        wb = lds_scratch_i32 + wave_id * fx.Int32(n_f * 4)
        for i in range_constexpr(n_f):
            _lds_store_i32(wb + fx.Int32(i * 4), cur[i])
    fx.barrier()
    best = [
        _lds_load_i32(lds_scratch_i32 + fx.Int32(i * 4)) for i in range_constexpr(n_f)
    ]
    for w in range_constexpr(1, num_waves):
        wb = lds_scratch_i32 + fx.Int32(w * n_f * 4)
        cand = [_lds_load_i32(wb + fx.Int32(i * 4)) for i in range_constexpr(n_f)]
        take = better_fn(cand, best)
        best = [take.select(c, o) for c, o in zip(cand, best)]
    return tuple(best)


def _eplb_commit_phase(
    *,
    tid,
    dev_comm,
    st,
    lms,
    lms_off,
    lsig,
    infl,
    tel,
    layer_id,
    rank: int,
    epr: int,
    queue_id: int,
):
    """Phase 2: wait for landed SDMA copy and publish the new replica into ``route_state``."""
    if tid == fx.Int32(0):
        t0_c = memrealtime()
        src_rank = lms[lms_off + fx.Int32(MIG_F_SRC_RANK)]
        dst_rank = lms[lms_off + fx.Int32(MIG_F_DST_RANK)]
        victim_slot = lms[lms_off + fx.Int32(MIG_F_VICTIM_SLOT)]
        sdma = cco.DevComm(dev_comm).sdma()
        if src_rank == fx.Int32(rank):
            sdma.quiet_queue(dst_rank, fx.Int32(queue_id))
        if dst_rank == fx.Int32(rank):
            sdma.wait_signal(src_rank, fx.Int32(queue_id), lsig[layer_id])
            comm_ops.fence_system_acquire()

        e_log = st[fx.Int32(0)]
        max_rep = st[fx.Int32(1)]
        lut_off = st[fx.Int32(2)]
        l2p_off = st[fx.Int32(3)]
        rcnt_off = st[fx.Int32(4)]
        ema_off = st[fx.Int32(5)]
        multi_off = ema_off + e_log
        hot_logical = lms[lms_off + fx.Int32(MIG_F_HOT_LOGICAL)]
        victim_pid = dst_rank * fx.Int32(epr) + victim_slot
        rc_h = st[rcnt_off + hot_logical]
        if rc_h < max_rep:
            h_l2p = l2p_off + hot_logical * max_rep
            st[h_l2p + rc_h] = victim_pid
            new_rc = rc_h + fx.Int32(1)
            st[rcnt_off + hot_logical] = new_rc
            h_lut = lut_off + hot_logical * fx.Int32(ROUTE_LUT_SLOTS)
            for s in range_constexpr(ROUTE_LUT_SLOTS):
                rep_idx = (fx.Int32(s) * new_rc) // fx.Int32(ROUTE_LUT_SLOTS)
                st[h_lut + fx.Int32(s)] = st[h_l2p + rep_idx]
            if rc_h == fx.Int32(1):
                n_multi = st[fx.Int32(6)]
                st[multi_off + n_multi] = hot_logical
                st[fx.Int32(6)] = n_multi + fx.Int32(1)
        lms[lms_off + fx.Int32(MIG_F_STATE)] = fx.Int32(MIG_IDLE)
        cur_inf = infl[fx.Int32(0)]
        infl[fx.Int32(0)] = (cur_inf > fx.Int32(0)).select(
            cur_inf - fx.Int32(1), fx.Int32(0)
        )
        t1_c = memrealtime()
        tel[fx.Int32(TEL_COMMIT_ACTIVE)] = tel[fx.Int32(TEL_COMMIT_ACTIVE)] + fx.Int64(
            1
        )
        tel[fx.Int32(TEL_COMMIT_WAIT_TICKS)] = tel[fx.Int32(TEL_COMMIT_WAIT_TICKS)] + (
            t1_c - t0_c
        )


def _eplb_compute_rank_loads(
    *,
    tid,
    lane,
    wave_id,
    st,
    e_log,
    max_rep,
    lut_off,
    l2p_off,
    rcnt_off,
    ema_off,
    is_decode,
    sbm_q4_64,
    lds_work_i32,
    rwave_off: int,
    rload_off: int,
    hot_red_off: int,
    ws: int,
    epr: int,
    wg_size: int,
    num_waves: int,
):
    """Pass 1: compute per-rank effective loads, total effective load, and total raw EMA.

    Stores final per-rank loads into ``lds[rload_off + r * 8]`` and returns
    ``(max_r, max_rl, min_r, min_rl, total_ema, total_raw_ema)``.
    """
    for r in range_constexpr(ws):
        _lds_store_i64(
            lds_work_i32 + (fx.Int32(r) * fx.Int32(wg_size) + tid) * fx.Int32(8),
            fx.Int64(0),
        )
    fx.barrier()

    my_raw_ema = fx.Int64(0)
    e = tid
    while e < e_log:
        em = st[ema_off + e]
        rc = st[rcnt_off + e]
        if (em > fx.Int32(0)) & (rc >= fx.Int32(1)):
            em64 = fx.Int64(em)
            my_raw_ema = my_raw_ema + em64
            if rc == fx.Int32(1):
                pid = st[l2p_off + e * max_rep]
                if pid >= fx.Int32(0):
                    ow = pid // fx.Int32(epr)
                    c1 = is_decode.select(
                        decode_cost_q4(em64, sbm_q4_64, is_i64=True), em64
                    )
                    addr = lds_work_i32 + (ow * fx.Int32(wg_size) + tid) * fx.Int32(8)
                    _lds_store_i64(addr, _lds_load_i64(addr) + c1)
            else:
                lut_b = lut_off + e * fx.Int32(ROUTE_LUT_SLOTS)
                if is_decode:
                    if rc == fx.Int32(2):
                        p0 = st[l2p_off + e * max_rep]
                        p1 = st[l2p_off + e * max_rep + fx.Int32(1)]
                        k0 = fx.Int32(0)
                        for s in range_constexpr(ROUTE_LUT_SLOTS):
                            k0 = k0 + (st[lut_b + fx.Int32(s)] == p0).select(
                                fx.Int32(1), fx.Int32(0)
                            )
                        em0 = (em64 * fx.Int64(k0)) >> fx.Int64(4)
                        em1 = em64 - em0
                        if (p0 >= fx.Int32(0)) & (em0 > fx.Int64(0)):
                            ow0 = p0 // fx.Int32(epr)
                            a0 = lds_work_i32 + (
                                ow0 * fx.Int32(wg_size) + tid
                            ) * fx.Int32(8)
                            _lds_store_i64(
                                a0,
                                _lds_load_i64(a0)
                                + decode_cost_q4(em0, sbm_q4_64, is_i64=True),
                            )
                        if (p1 >= fx.Int32(0)) & (em1 > fx.Int64(0)):
                            ow1 = p1 // fx.Int32(epr)
                            a1 = lds_work_i32 + (
                                ow1 * fx.Int32(wg_size) + tid
                            ) * fx.Int32(8)
                            _lds_store_i64(
                                a1,
                                _lds_load_i64(a1)
                                + decode_cost_q4(em1, sbm_q4_64, is_i64=True),
                            )
                    else:
                        for j in range(fx.Int32(0), rc, fx.Int32(1)):
                            pj = st[l2p_off + e * max_rep + j]
                            if pj >= fx.Int32(0):
                                kj = fx.Int32(0)
                                for s in range_constexpr(ROUTE_LUT_SLOTS):
                                    kj = kj + (st[lut_b + fx.Int32(s)] == pj).select(
                                        fx.Int32(1), fx.Int32(0)
                                    )
                                if kj > fx.Int32(0):
                                    emj = (em64 * fx.Int64(kj)) >> fx.Int64(4)
                                    if emj > fx.Int64(0):
                                        owj = pj // fx.Int32(epr)
                                        aj = lds_work_i32 + (
                                            owj * fx.Int32(wg_size) + tid
                                        ) * fx.Int32(8)
                                        _lds_store_i64(
                                            aj,
                                            _lds_load_i64(aj)
                                            + decode_cost_q4(
                                                emj, sbm_q4_64, is_i64=True
                                            ),
                                        )
                else:
                    per_s = em64 >> fx.Int64(4)
                    rem_s = em & fx.Int32(15)
                    for s in range_constexpr(ROUTE_LUT_SLOTS):
                        ps = st[lut_b + fx.Int32(s)]
                        if ps >= fx.Int32(0):
                            ow = ps // fx.Int32(epr)
                            sh = per_s + (fx.Int32(s) < rem_s).select(
                                fx.Int64(1), fx.Int64(0)
                            )
                            a_s = lds_work_i32 + (
                                ow * fx.Int32(wg_size) + tid
                            ) * fx.Int32(8)
                            _lds_store_i64(a_s, _lds_load_i64(a_s) + sh)
        e = e + fx.Int32(wg_size)

    # Reduce total_raw_ema across all 256 threads via hot_red_off (8B per wave).
    for d in range_constexpr(6):
        my_raw_ema = my_raw_ema + _bperm_i64(my_raw_ema, lane ^ fx.Int32(1 << (5 - d)))
    if lane == fx.Int32(0):
        _lds_store_i64(
            lds_work_i32 + fx.Int32(hot_red_off) + wave_id * fx.Int32(8), my_raw_ema
        )
    fx.barrier()
    total_raw_ema = fx.Int64(0)
    for w in range_constexpr(num_waves):
        total_raw_ema = total_raw_ema + _lds_load_i64(
            lds_work_i32 + fx.Int32(hot_red_off + w * 8)
        )

    # Reduce per-rank wave sums into dedicated rwave_off (disjoint from per-thread slots).
    for r in range_constexpr(ws):
        acc = _lds_load_i64(
            lds_work_i32 + (fx.Int32(r) * fx.Int32(wg_size) + tid) * fx.Int32(8)
        )
        for d in range_constexpr(6):
            acc = acc + _bperm_i64(acc, lane ^ fx.Int32(1 << (5 - d)))
        if lane == fx.Int32(0):
            _lds_store_i64(
                lds_work_i32
                + fx.Int32(rwave_off)
                + (fx.Int32(r) * fx.Int32(num_waves) + wave_id) * fx.Int32(8),
                acc,
            )
    fx.barrier()

    if tid < fx.Int32(ws):
        s_r = fx.Int64(0)
        for w in range_constexpr(num_waves):
            s_r = s_r + _lds_load_i64(
                lds_work_i32
                + fx.Int32(rwave_off)
                + (tid * fx.Int32(num_waves) + fx.Int32(w)) * fx.Int32(8)
            )
        _lds_store_i64(lds_work_i32 + fx.Int32(rload_off) + tid * fx.Int32(8), s_r)
    fx.barrier()

    total_ema = fx.Int64(0)
    max_rl = fx.Int64(-1)
    max_r = fx.Int32(-1)
    min_rl = fx.Int64(0x7FFFFFFFFFFFFFFF)
    min_r = fx.Int32(-1)
    for r in range_constexpr(ws):
        rl = _lds_load_i64(lds_work_i32 + fx.Int32(rload_off + r * 8))
        total_ema = total_ema + rl
        if rl > max_rl:
            max_rl = rl
            max_r = fx.Int32(r)
        if rl < min_rl:
            min_rl = rl
            min_r = fx.Int32(r)
    return max_r, max_rl, min_r, min_rl, total_ema, total_raw_ema


def _eplb_elect_direct(
    *,
    tid,
    lane,
    wave_id,
    st,
    e_log,
    max_rep,
    lut_off,
    l2p_off,
    rcnt_off,
    ema_off,
    is_decode,
    sbm_q4_64,
    max_r,
    max_rl,
    total_ema,
    min_ratio_num,
    min_ratio_den,
    lds_work_i32,
    rload_off: int,
    hot_red_off: int,
    vic_red_off: int,
    ws: int,
    epr: int,
    wg_size: int,
    num_waves: int,
):
    """Pass 2 & 3: elect hottest expert on ``max_r`` and best cold-rank victim slot."""
    # Pass 2: hottest expert actively routed onto max_r with rc < max_rep.
    best_e = fx.Int32(-1)
    best_sc = fx.Int32(-1)
    best_em = fx.Int32(0)
    best_rc = fx.Int32(1)
    e = tid
    while e < e_log:
        rc = st[rcnt_off + e]
        em = st[ema_off + e]
        if (em > fx.Int32(0)) & (rc >= fx.Int32(1)) & (rc < max_rep):
            s_max = fx.Int32(0)
            if rc == fx.Int32(1):
                pid = st[l2p_off + e * max_rep]
                if (pid >= fx.Int32(0)) & ((pid // fx.Int32(epr)) == max_r):
                    s_max = fx.Int32(ROUTE_LUT_SLOTS)
            else:
                lut_b = lut_off + e * fx.Int32(ROUTE_LUT_SLOTS)
                for s in range_constexpr(ROUTE_LUT_SLOTS):
                    ps = st[lut_b + fx.Int32(s)]
                    s_max = s_max + (
                        (ps >= fx.Int32(0)) & ((ps // fx.Int32(epr)) == max_r)
                    ).select(fx.Int32(1), fx.Int32(0))
            if s_max > fx.Int32(0):
                sh_max = fx.Int32((fx.Int64(em) * fx.Int64(s_max)) >> fx.Int64(4))
                sh_max = (sh_max > fx.Int32(0)).select(sh_max, fx.Int32(1))
                sc = is_decode.select(
                    fx.Int32(decode_cost_q4(fx.Int64(sh_max), sbm_q4_64, is_i64=True)),
                    sh_max,
                )
                if (sc > best_sc) | ((sc == best_sc) & (e < best_e)):
                    best_e = e
                    best_sc = sc
                    best_em = em
                    best_rc = rc
        e = e + fx.Int32(wg_size)

    def _better_hot(c, o):
        return (c[0] >= fx.Int32(0)) & (
            (o[0] < fx.Int32(0)) | (c[1] > o[1]) | ((c[1] == o[1]) & (c[0] < o[0]))
        )

    hot_e, hot_score, hot_em, hot_rc = _wg_reduce_best(
        (best_e, best_sc, best_em, best_rc),
        _better_hot,
        lane=lane,
        wave_id=wave_id,
        lds_scratch_i32=lds_work_i32 + fx.Int32(hot_red_off),
        num_waves=num_waves,
    )

    ratio_ok = fx.Int32(0) == fx.Int32(1)
    src_pid_best = fx.Int32(-1)
    vic_e = fx.Int32(-1)
    vic_rc = fx.Int32(1)
    vic_pid = fx.Int32(-1)
    vic_pos = fx.Int32(-1)
    if hot_e >= fx.Int32(0):
        # Bitmask of ranks already holding hot_e + canonical source PID on max_r.
        hot_mask = fx.Int32(0)
        src_pid_best = fx.Int32(-1)
        h_l2p = l2p_off + hot_e * max_rep
        for j in range(fx.Int32(0), hot_rc, fx.Int32(1)):
            pid = st[h_l2p + j]
            if pid >= fx.Int32(0):
                r_p = pid // fx.Int32(epr)
                hot_mask = hot_mask | (fx.Int32(1) << r_p)
                if (r_p == max_r) & (src_pid_best < fx.Int32(0)):
                    src_pid_best = pid

        # Pass 3: victim slot on a cold rank (rl * ws <= total_ema) not already holding hot_e.
        hot_c_full = is_decode.select(
            decode_cost_q4(fx.Int64(hot_em), sbm_q4_64, is_i64=True),
            fx.Int64(hot_em) // fx.Int64(hot_rc + fx.Int32(1)),
        )
        v_e = fx.Int32(-1)
        v_inact = fx.Int32(-1)
        v_sc = fx.Int32(0x7FFFFFFF)
        v_rc = fx.Int32(2)
        v_pid = fx.Int32(-1)
        v_pos = fx.Int32(-1)
        e = tid
        while e < e_log:
            rc = st[rcnt_off + e]
            if (e != hot_e) & (rc > fx.Int32(1)):
                em = st[ema_off + e]
                b_l = l2p_off + e * max_rep
                b_lut = lut_off + e * fx.Int32(ROUTE_LUT_SLOTS)
                for j in range(fx.Int32(0), rc, fx.Int32(1)):
                    pid = st[b_l + j]
                    if pid >= fx.Int32(0):
                        dr = pid // fx.Int32(epr)
                        dr_rl = _lds_load_i64(
                            lds_work_i32 + fx.Int32(rload_off) + dr * fx.Int32(8)
                        )
                        if (
                            (dr != max_r)
                            & ((hot_mask & (fx.Int32(1) << dr)) == fx.Int32(0))
                            & (dr_rl * fx.Int64(ws) <= total_ema)
                        ):
                            # Verify at least one other replica survives on a different rank.
                            other = fx.Int32(0)
                            for j2 in range(fx.Int32(0), rc, fx.Int32(1)):
                                if j2 != j:
                                    p2 = st[b_l + j2]
                                    if (p2 >= fx.Int32(0)) & (
                                        (p2 // fx.Int32(epr)) != dr
                                    ):
                                        other = fx.Int32(1)
                            if other != fx.Int32(0):
                                # Check whether this replica is unused in the current LUT.
                                lut_hits = fx.Int32(0)
                                for s in range_constexpr(ROUTE_LUT_SLOTS):
                                    lut_hits = lut_hits + (
                                        st[b_lut + fx.Int32(s)] == pid
                                    ).select(fx.Int32(1), fx.Int32(0))
                                inact = (lut_hits == fx.Int32(0)).select(
                                    fx.Int32(1), fx.Int32(0)
                                )
                                sc = is_decode.select(
                                    fx.Int32(
                                        (inact != fx.Int32(0)).select(
                                            fx.Int64(0),
                                            decode_cost_q4(
                                                fx.Int64(em), sbm_q4_64, is_i64=True
                                            ),
                                        )
                                    ),
                                    em // (rc - fx.Int32(1)),
                                )
                                # Predicted post-move dst load must stay strictly below max_rl.
                                dst_after = dr_rl + hot_c_full - fx.Int64(sc)
                                if dst_after < max_rl:
                                    better = (
                                        (v_e < fx.Int32(0))
                                        | (inact > v_inact)
                                        | (
                                            (inact == v_inact)
                                            & ((sc < v_sc) | ((sc == v_sc) & (e < v_e)))
                                        )
                                    )
                                    if better:
                                        v_e = e
                                        v_inact = inact
                                        v_sc = sc
                                        v_rc = rc
                                        v_pid = pid
                                        v_pos = j
            e = e + fx.Int32(wg_size)

        def _better_vic(c, o):
            return (c[0] >= fx.Int32(0)) & (
                (o[0] < fx.Int32(0))
                | (c[1] > o[1])
                | ((c[1] == o[1]) & ((c[2] < o[2]) | ((c[2] == o[2]) & (c[0] < o[0]))))
            )

        vic_e, vic_inact, vic_sc, vic_rc, vic_pid, vic_pos = _wg_reduce_best(
            (v_e, v_inact, v_sc, v_rc, v_pid, v_pos),
            _better_vic,
            lane=lane,
            wave_id=wave_id,
            lds_scratch_i32=lds_work_i32 + fx.Int32(vic_red_off),
            num_waves=num_waves,
        )

        # Predicted max-rank-load guard + hysteresis ratio check.
        pred_ok = fx.Int32(0)
        hyst_ok = fx.Int32(0)
        if (vic_e >= fx.Int32(0)) & (src_pid_best >= fx.Int32(0)):
            ok_flag = fx.Int32(1)
            if is_decode:
                if vic_inact == fx.Int32(0):
                    # Active victim: verify a surviving rank can absorb vic_e without >= max_rl.
                    vic_em_d = st[ema_off + vic_e]
                    vic_cost_d = decode_cost_q4(
                        fx.Int64(vic_em_d), sbm_q4_64, is_i64=True
                    )
                    v_l2p_d = l2p_off + vic_e * max_rep
                    best_rem_rl = fx.Int64(0x7FFFFFFFFFFFFFFF)
                    for j in range(fx.Int32(0), vic_rc, fx.Int32(1)):
                        if j != vic_pos:
                            pj = st[v_l2p_d + j]
                            if pj >= fx.Int32(0):
                                rj = pj // fx.Int32(epr)
                                rlj = _lds_load_i64(
                                    lds_work_i32
                                    + fx.Int32(rload_off)
                                    + rj * fx.Int32(8)
                                )
                                if rlj < best_rem_rl:
                                    best_rem_rl = rlj
                    if (vic_cost_d > fx.Int64(0)) & (
                        (best_rem_rl + vic_cost_d) >= max_rl
                    ):
                        ok_flag = fx.Int32(0)
                vic_denom = (vic_sc > fx.Int32(0)).select(fx.Int64(vic_sc), fx.Int64(1))
                if fx.Int64(hot_score) * fx.Int64(
                    min_ratio_den
                ) >= vic_denom * fx.Int64(min_ratio_num):
                    hyst_ok = fx.Int32(1)
            else:
                vic_em_p = st[ema_off + vic_e]
                vic_old_sh = fx.Int64(vic_em_p) // fx.Int64(vic_rc)
                vic_new_sh = fx.Int64(vic_em_p) // fx.Int64(vic_rc - fx.Int32(1))
                vic_delta_p = vic_new_sh - vic_old_sh
                v_l2p_p = l2p_off + vic_e * max_rep
                for j in range(fx.Int32(0), vic_rc, fx.Int32(1)):
                    if j != vic_pos:
                        pj = st[v_l2p_p + j]
                        if pj >= fx.Int32(0):
                            rj = pj // fx.Int32(epr)
                            rlj = _lds_load_i64(
                                lds_work_i32 + fx.Int32(rload_off) + rj * fx.Int32(8)
                            )
                            if (vic_delta_p > fx.Int64(0)) & (
                                (rlj + vic_delta_p) >= max_rl
                            ):
                                ok_flag = fx.Int32(0)
                vic_disp = (vic_new_sh > fx.Int64(0)).select(vic_new_sh, fx.Int64(1))
                if fx.Int64(hot_score) * fx.Int64(min_ratio_den) >= vic_disp * fx.Int64(
                    min_ratio_num
                ):
                    hyst_ok = fx.Int32(1)
            pred_ok = ok_flag

        ratio_ok = (
            (vic_e >= fx.Int32(0))
            & (src_pid_best >= fx.Int32(0))
            & (pred_ok != fx.Int32(0))
            & (hyst_ok != fx.Int32(0))
        )
    return ratio_ok, hot_e, src_pid_best, vic_e, vic_rc, vic_pid, vic_pos


def _eplb_elect_recycle_swap(
    *,
    tid,
    lane,
    wave_id,
    st,
    e_log,
    max_rep,
    lut_off,
    l2p_off,
    rcnt_off,
    ema_off,
    max_r,
    min_r,
    min_ratio_num,
    min_ratio_den,
    lds_work_i32,
    vm_red_off: int,
    cold_red_off: int,
    r1_red_off: int,
    epr: int,
    wg_size: int,
    num_waves: int,
):
    """Pass 3B: zero-downtime pairwise recycle-swap when direct replication is blocked."""
    vm_e = fx.Int32(-1)
    vm_inact = fx.Int32(-1)
    vm_em = fx.Int32(0x7FFFFFFF)
    vm_rc = fx.Int32(2)
    vm_pid = fx.Int32(-1)
    vm_pos = fx.Int32(-1)
    cold_e = fx.Int32(-1)
    cold_em = fx.Int32(0x7FFFFFFF)
    cold_pid = fx.Int32(-1)
    best_r1_em = fx.Int32(0)

    e = tid
    while e < e_log:
        rc = st[rcnt_off + e]
        em = st[ema_off + e]
        b_l = l2p_off + e * max_rep
        if rc == fx.Int32(1):
            p0 = st[b_l]
            if p0 >= fx.Int32(0):
                p0_r = p0 // fx.Int32(epr)
                if p0_r == max_r:
                    if em > best_r1_em:
                        best_r1_em = em
                elif p0_r == min_r:
                    if (
                        (cold_e < fx.Int32(0))
                        | (em < cold_em)
                        | ((em == cold_em) & (e < cold_e))
                    ):
                        cold_e = e
                        cold_em = em
                        cold_pid = p0
        elif rc > fx.Int32(1):
            b_lut = lut_off + e * fx.Int32(ROUTE_LUT_SLOTS)
            for j in range(fx.Int32(0), rc, fx.Int32(1)):
                pid = st[b_l + j]
                if (pid >= fx.Int32(0)) & ((pid // fx.Int32(epr)) == max_r):
                    other = fx.Int32(0)
                    for j2 in range(fx.Int32(0), rc, fx.Int32(1)):
                        if j2 != j:
                            p2 = st[b_l + j2]
                            if (p2 >= fx.Int32(0)) & ((p2 // fx.Int32(epr)) != max_r):
                                other = fx.Int32(1)
                    if other != fx.Int32(0):
                        lut_hits = fx.Int32(0)
                        for s in range_constexpr(ROUTE_LUT_SLOTS):
                            lut_hits = lut_hits + (
                                st[b_lut + fx.Int32(s)] == pid
                            ).select(fx.Int32(1), fx.Int32(0))
                        inact = (lut_hits == fx.Int32(0)).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                        better = (
                            (vm_e < fx.Int32(0))
                            | (inact > vm_inact)
                            | (
                                (inact == vm_inact)
                                & ((em < vm_em) | ((em == vm_em) & (e < vm_e)))
                            )
                        )
                        if better:
                            vm_e = e
                            vm_inact = inact
                            vm_em = em
                            vm_rc = rc
                            vm_pid = pid
                            vm_pos = j
        e = e + fx.Int32(wg_size)

    def _better_vm(c, o):
        return (c[0] >= fx.Int32(0)) & (
            (o[0] < fx.Int32(0))
            | (c[1] > o[1])
            | ((c[1] == o[1]) & ((c[2] < o[2]) | ((c[2] == o[2]) & (c[0] < o[0]))))
        )

    vm_e, _, _, vm_rc, vm_pid, vm_pos = _wg_reduce_best(
        (vm_e, vm_inact, vm_em, vm_rc, vm_pid, vm_pos),
        _better_vm,
        lane=lane,
        wave_id=wave_id,
        lds_scratch_i32=lds_work_i32 + fx.Int32(vm_red_off),
        num_waves=num_waves,
    )

    def _better_cold(c, o):
        return (c[0] >= fx.Int32(0)) & (
            (o[0] < fx.Int32(0)) | (c[1] < o[1]) | ((c[1] == o[1]) & (c[0] < o[0]))
        )

    cold_e, cold_em, cold_pid = _wg_reduce_best(
        (cold_e, cold_em, cold_pid),
        _better_cold,
        lane=lane,
        wave_id=wave_id,
        lds_scratch_i32=lds_work_i32 + fx.Int32(cold_red_off),
        num_waves=num_waves,
    )
    # Reduce max single-replica EMA on max_r across the workgroup (disjoint scratch).
    best_r1_em = _wg_reduce_best(
        (best_r1_em,),
        lambda c, o: c[0] > o[0],
        lane=lane,
        wave_id=wave_id,
        lds_scratch_i32=lds_work_i32 + fx.Int32(r1_red_off),
        num_waves=num_waves,
    )[0]

    cold_denom = (cold_em > fx.Int32(0)).select(cold_em, fx.Int32(1))
    swap_ok = (
        (vm_e >= fx.Int32(0))
        & (cold_e >= fx.Int32(0))
        & (cold_e != vm_e)
        & (best_r1_em > fx.Int32(0))
        & (
            fx.Int64(best_r1_em) * fx.Int64(min_ratio_den)
            >= fx.Int64(cold_denom) * fx.Int64(min_ratio_num)
        )
    )
    return swap_ok, cold_e, cold_pid, vm_e, vm_rc, vm_pid, vm_pos


def _eplb_publish_and_submit(
    *,
    tid,
    lane,
    wave_id,
    dev_comm,
    st,
    e_log,
    max_rep,
    lut_off,
    l2p_off,
    rcnt_off,
    multi_off,
    mig_seq_t,
    lms,
    lms_off,
    lsig,
    infl,
    sigs,
    lg,
    lg_base,
    tel,
    arg_peer_layer_ptrs,
    arg_peer_layer_strides,
    arg_p2p_drain_ack,
    layer_id,
    step_after,
    commit_delay,
    cooldown_steps,
    hot_e,
    src_pid_best,
    vic_e,
    vic_rc,
    vic_pid,
    vic_pos,
    is_swap,
    lds_work_i32,
    multi_cnt_off: int,
    rank: int,
    ws: int,
    epr: int,
    queue_id: int,
    region_sizes: tuple[int, ...],
    wg_size: int,
    num_waves: int,
):
    """Pass 4: remove victim slot from routing state, run drain_ack, and issue SDMA copy."""
    n_reg = len(region_sizes)
    new_rc_v = vic_rc - fx.Int32(1)

    # Rebuild multi_list in parallel across 256 threads.
    n_multi = fx.Int32(0)
    base_e = fx.Int32(0)
    while base_e < e_log:
        e = base_e + tid
        is_m = fx.Int32(0)
        if e < e_log:
            rc_eff = (e == vic_e).select(new_rc_v, st[rcnt_off + e])
            if rc_eff > fx.Int32(1):
                is_m = fx.Int32(1)
        incl = _wave_inclusive_scan_i32(is_m, lane)
        w_tot = _bperm_i32(incl, fx.Int32(63))
        if lane == fx.Int32(0):
            _lds_store_i32(
                lds_work_i32 + fx.Int32(multi_cnt_off) + wave_id * fx.Int32(4), w_tot
            )
        fx.barrier()
        w_off = fx.Int32(0)
        chunk_tot = fx.Int32(0)
        for w in range_constexpr(num_waves):
            wc = _lds_load_i32(lds_work_i32 + fx.Int32(multi_cnt_off + w * 4))
            w_off = (fx.Int32(w) < wave_id).select(w_off + wc, w_off)
            chunk_tot = chunk_tot + wc
        fx.barrier()
        if is_m != fx.Int32(0):
            st[multi_off + n_multi + w_off + incl - fx.Int32(1)] = e
        n_multi = n_multi + chunk_tot
        base_e = base_e + fx.Int32(wg_size)

    if tid == fx.Int32(0):
        # Remove victim replica from log2phy and LUT.
        v_l2p = l2p_off + vic_e * max_rep
        for j in range(vic_pos, new_rc_v, fx.Int32(1)):
            st[v_l2p + j] = st[v_l2p + j + fx.Int32(1)]
        st[v_l2p + new_rc_v] = fx.Int32(-1)
        st[rcnt_off + vic_e] = new_rc_v
        st[fx.Int32(6)] = n_multi
        v_lut = lut_off + vic_e * fx.Int32(ROUTE_LUT_SLOTS)
        for s in range_constexpr(ROUTE_LUT_SLOTS):
            rep_idx = (fx.Int32(s) * new_rc_v) // fx.Int32(ROUTE_LUT_SLOTS)
            st[v_lut + fx.Int32(s)] = st[v_l2p + rep_idx]

        src_rank = src_pid_best // fx.Int32(epr)
        src_slot = src_pid_best - src_rank * fx.Int32(epr)
        dst_rank = vic_pid // fx.Int32(epr)
        victim_slot = vic_pid - dst_rank * fx.Int32(epr)
        new_seq = mig_seq_t[fx.Int32(0)] + fx.Int32(1)
        mig_seq_t[fx.Int32(0)] = new_seq

        sig_idx = src_rank * fx.Int32(ws) + dst_rank
        sig_exp = sigs[sig_idx] + fx.Int64(1)
        sigs[sig_idx] = sig_exp
        lsig[layer_id] = sig_exp

        lms[lms_off + fx.Int32(MIG_F_HOT_LOGICAL)] = hot_e
        lms[lms_off + fx.Int32(MIG_F_SRC_RANK)] = src_rank
        lms[lms_off + fx.Int32(MIG_F_SRC_SLOT)] = src_slot
        lms[lms_off + fx.Int32(MIG_F_DST_RANK)] = dst_rank
        lms[lms_off + fx.Int32(MIG_F_VICTIM_SLOT)] = victim_slot
        lms[lms_off + fx.Int32(MIG_F_COMMIT_STEP)] = step_after + commit_delay
        lms[lms_off + fx.Int32(MIG_F_SEQ)] = new_seq

        cd_min = commit_delay + fx.Int32(1)
        cd_swap = (cd_min < cooldown_steps).select(cd_min, cooldown_steps)
        eff_cd = (is_swap != fx.Int32(0)).select(cd_swap, cooldown_steps)
        lg[lg_base] = fx.Int32(0)
        lg[lg_base + fx.Int32(1)] = step_after + eff_cd

        tel[fx.Int32(TEL_ELECTIONS_OK)] = tel[fx.Int32(TEL_ELECTIONS_OK)] + fx.Int64(1)
        if is_swap != fx.Int32(0):
            tel[fx.Int32(TEL_SWAPS)] = tel[fx.Int32(TEL_SWAPS)] + fx.Int64(1)

        # Epoch-tagged drain_ack retirement handshake + direct HIP IPC SDMA submit.
        t0_s = memrealtime()
        mig_seq_64 = fx.Int64(new_seq)
        p_ack = ptr_buf_tensor(arg_p2p_drain_ack, fx.Int64)
        if dst_rank == fx.Int32(rank):
            comm_ops.fence_system_release()
            comm_ops.store_i64_global_system_monotonic(
                p_ack[fx.Int32(rank)], mig_seq_64
            )
        if src_rank == fx.Int32(rank):
            dst_ack_ptr = p_ack[dst_rank]
            seen_ack = fx.Int64(comm_ops.load_i64_acquire(dst_ack_ptr))
            while seen_ack < mig_seq_64:
                rocdl.s_sleep(1)
                seen_ack = fx.Int64(comm_ops.load_i64_acquire(dst_ack_ptr))
            comm_ops.fence_system_acquire()
            pptrs = ptr_buf_tensor(arg_peer_layer_ptrs, fx.Int64)
            pstrides = ptr_buf_tensor(arg_peer_layer_strides, fx.Int64)
            src_base = (layer_id * fx.Int32(ws) + src_rank) * fx.Int32(n_reg)
            dst_base = (layer_id * fx.Int32(ws) + dst_rank) * fx.Int32(n_reg)
            if (pptrs[src_base] != fx.Int64(0)) & (pptrs[dst_base] != fx.Int64(0)):
                comm_ops.fence_system_release()
                sdma = cco.DevComm(dev_comm).sdma()
                for k in range_constexpr(n_reg):
                    src_va = (
                        pptrs[src_base + fx.Int32(k)]
                        + fx.Int64(src_slot) * pstrides[src_base + fx.Int32(k)]
                    )
                    dst_va = (
                        pptrs[dst_base + fx.Int32(k)]
                        + fx.Int64(victim_slot) * pstrides[dst_base + fx.Int32(k)]
                    )
                    is_last = k == n_reg - 1
                    sdma.put_ptr(
                        dst_rank,
                        dst_va,
                        src_va,
                        fx.Int64(region_sizes[k]),
                        fx.Int32(queue_id),
                        coop=cco.CoopScope.THREAD,
                        local_signal=is_last,
                        remote_signal=is_last,
                        aggregate=True,
                    )
                sdma.commit(dst_rank, fx.Int32(queue_id), coop=cco.CoopScope.THREAD)
        lms[lms_off + fx.Int32(MIG_F_STATE)] = fx.Int32(MIG_COPYING)
        infl[fx.Int32(0)] = infl[fx.Int32(0)] + fx.Int32(1)
        t1_s = memrealtime()
        tel[fx.Int32(TEL_SUBMIT_ACTIVE)] = tel[fx.Int32(TEL_SUBMIT_ACTIVE)] + fx.Int64(
            1
        )
        tel[fx.Int32(TEL_SUBMIT_TICKS)] = tel[fx.Int32(TEL_SUBMIT_TICKS)] + (
            t1_s - t0_s
        )


_TRACED_COMMIT = comm_ops.traced(_eplb_commit_phase)
_TRACED_RANK_LOADS = comm_ops.traced(_eplb_compute_rank_loads)
_TRACED_ELECT_DIRECT = comm_ops.traced(_eplb_elect_direct)
_TRACED_ELECT_SWAP = comm_ops.traced(_eplb_elect_recycle_swap)
_TRACED_PUBLISH_SUBMIT = comm_ops.traced(_eplb_publish_and_submit)


@functools.cache
def _build_drain_sdma_kernel(rank: int, world_size: int, queue_id: int):
    """1-WG kernel to drain all pending SDMA transfers on ``queue_id`` for this rank."""
    ws = int(world_size)

    @flyc.kernel(
        name=f"async_eplb_drain_sdma_r{rank}_w{ws}_q{queue_id}",
        known_block_size=[64, 1, 1],
    )
    def _drain(dev_comm: fx.Int64, arg_sig_counts: fx.Int64):
        if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
            sigs = ptr_buf_tensor(arg_sig_counts, fx.Int64)
            sdma = cco.DevComm(dev_comm).sdma()
            for peer in range_constexpr(ws):
                if peer != rank:
                    if sigs[fx.Int32(rank * ws + peer)] > fx.Int64(0):
                        sdma.quiet_queue(fx.Int32(peer), fx.Int32(queue_id))
                    in_sig = sigs[fx.Int32(peer * ws + rank)]
                    if in_sig > fx.Int64(0):
                        sdma.wait_signal(fx.Int32(peer), fx.Int32(queue_id), in_sig)
            comm_ops.fence_system_acquire()

    @flyc.jit
    def launch(dev_comm: fx.Int64, arg_sig_counts: fx.Int64, stream: fx.Stream):
        _drain(dev_comm, arg_sig_counts).launch(
            grid=(1, 1, 1), block=(64, 1, 1), stream=stream
        )

    return launch


@functools.cache
def _build_fused_lplb_eplb_direct_kernel(
    rank: int,
    world_size: int,
    epr: int,
    queue_id: int,
    region_sizes: tuple[int, ...],
    phys_cnt_stride: int,
    slot_direct: bool,
    default_sbm: int = 64,
):
    """Single 1-WG fused LPLB + zero-staging direct HIP IPC Async SDMA EPLB kernel.

    ``arg_num_passes`` controls the mode:
      * ``>= 1``: fused forward mode (LPLB ``route_state_update`` + commit + elect/submit)
      * ``== 0``: post-step full mode (skip LPLB, run commit or elect/submit)
      * ``<  0``: post-step advance-only mode (skip LPLB and elect, only commit)
    """
    ws = int(world_size)
    n_reg = len(region_sizes)
    wg_size = 256
    num_waves = wg_size // 64
    default_sbm_q4 = int(default_sbm) * 16

    # LDS layout shared sequentially between Phase 1 (LPLB) and Phase 3 (election).
    # Every reduction has its own scratch slice so adjacent waves never race.
    rwave_off = ws * wg_size * 8
    rload_off = rwave_off + ws * num_waves * 8
    hot_red_off = rload_off + ws * 8
    vic_red_off = hot_red_off + num_waves * 32
    vm_red_off = vic_red_off + num_waves * 24
    cold_red_off = vm_red_off + num_waves * 24
    r1_red_off = cold_red_off + num_waves * 16
    multi_cnt_off = r1_red_off + num_waves * 8
    streak_off = multi_cnt_off + num_waves * 4
    eplb_lds_bytes = ((streak_off + 16 + 15) // 16) * 16
    lplb_lds_bytes = (
        0
        if phys_cnt_stride == 0
        else min(16000, max(256, fast_eplb_lds_ints(ws, epr))) * 4
    )
    lds_bytes = max(lplb_lds_bytes, eplb_lds_bytes)

    @fx.struct
    class FusedDirectLds:
        buf: fx.Array[fx.Int32, lds_bytes // 4, 16]

    @flyc.kernel(
        name=(
            f"mega_moe_fused_direct_lplb_eplb_r{rank}_w{ws}_e{int(epr)}_q{queue_id}"
            f"_nr{n_reg}_ps{int(phys_cnt_stride)}_d{int(slot_direct)}_s{int(default_sbm)}"
        ),
        known_block_size=[wg_size, 1, 1],
    )
    def _fused_direct(
        dev_comm: fx.Int64,
        arg_route_state: fx.Int64,
        arg_p2p_phys: fx.Int64,
        arg_expected: fx.Int64,
        arg_mig_seq: fx.Int64,
        arg_layer_mig_state: fx.Int64,
        arg_layer_mig_sig: fx.Int64,
        arg_inflight_state: fx.Int64,
        arg_sig_counts: fx.Int64,
        arg_layer_gate: fx.Int64,
        arg_policy_cfg: fx.Int64,
        arg_peer_layer_ptrs: fx.Int64,
        arg_peer_layer_strides: fx.Int64,
        arg_p2p_drain_ack: fx.Int64,
        arg_telemetry: fx.Int64,
        layer_id: fx.Int32,
        arg_num_passes: fx.Int32,
        arg_route_in_ids: fx.Int64,
        arg_route_out_ids: fx.Int64,
        arg_route_state_cur: fx.Int64,
        route_n_total: fx.Int32,
        route_topk: fx.Int32,
        arg_local_counts: fx.Int64,
    ):
        bid = fx.Int32(fx.block_idx.x)
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid & fx.Int32(63)
        wave_id = tid >> fx.Int32(6)
        lds = fx.SharedAllocator().allocate(FusedDirectLds).peek()
        lds_work_i32 = fx.Int32(fx.ptrtoint(lds.buf.ptr))
        lds_work_i64 = fx.Int64(fx.ptrtoint(lds.buf.ptr))

        if bid > fx.Int32(0):
            r_idx = (bid - fx.Int32(1)) * fx.Int32(wg_size) + tid
            if r_idx < route_n_total:
                r_in = ptr_buf_tensor(arg_route_in_ids, fx.Int32)
                r_out = ptr_buf_tensor(arg_route_out_ids, fx.Int32)
                r_st = ptr_buf_tensor(arg_route_state_cur, fx.Int32)
                r_out[r_idx] = fast_eplb_resolve_id(
                    r_st, r_in[r_idx], r_idx // route_topk, rank=rank
                )
        else:
            st = ptr_buf_tensor(arg_route_state, fx.Int32)
            mig_seq_t = ptr_buf_tensor(arg_mig_seq, fx.Int32)
            lms = ptr_buf_tensor(arg_layer_mig_state, fx.Int32)
            lsig = ptr_buf_tensor(arg_layer_mig_sig, fx.Int64)
            infl = ptr_buf_tensor(arg_inflight_state, fx.Int32)
            lms_off = layer_id * fx.Int32(MIG_STATE_WORDS)
            tel = ptr_buf_tensor(arg_telemetry, fx.Int64)

            cfg_pre = ptr_buf_tensor(arg_policy_cfg, fx.Int32)
            max_inflight_pre = cfg_pre[fx.Int32(CFG_MAX_INFLIGHT)]
            is_post_step = arg_num_passes <= fx.Int32(0)
            post_allow_elect = arg_num_passes == fx.Int32(0)
            algo_raw = st[fx.Int32(8)]
            auto_resolved = is_post_step.select(
                st[fx.Int32(RS_HDR_LAST_ALGO)],
                fx.Int32(LPLB_ALGO_DECODE if slot_direct else LPLB_ALGO_PREFILL),
            )
            algo_pre = (algo_raw == fx.Int32(LPLB_ALGO_AUTO)).select(
                auto_resolved, algo_raw
            )
            sbm_raw = st[fx.Int32(12)]
            last_sbm = st[fx.Int32(RS_HDR_LAST_SBM_Q4)]
            post_sbm_default = (last_sbm > fx.Int32(0)).select(
                last_sbm, fx.Int32(default_sbm_q4)
            )
            sbm_q4_i32 = (sbm_raw >= fx.Int32(0)).select(
                sbm_raw,
                is_post_step.select(post_sbm_default, fx.Int32(default_sbm_q4)),
            )
            umask_pre = st[fx.Int32(9)]
            step_before = st[fx.Int32(7)]
            lplb_on = algo_pre != fx.Int32(LPLB_ALGO_OFF)
            eplb_on = max_inflight_pre > fx.Int32(0)
            is_active = lplb_on | eplb_on
            ema_only_flag = ((not lplb_on) & eplb_on).select(fx.Int32(1), fx.Int32(0))
            eff_regime = lplb_on.select(algo_pre, auto_resolved)
            did_lplb_update = (
                (not is_post_step)
                & is_active
                & ((step_before & umask_pre) == fx.Int32(0))
            )
            l_state_pre = lms[lms_off + fx.Int32(MIG_F_STATE)]
            fx.barrier()

            # Fast-path early exit when neither LPLB update nor EPLB work is due.
            if (
                (not did_lplb_update)
                & (not (post_allow_elect & eplb_on))
                & (l_state_pre == fx.Int32(MIG_IDLE))
            ):
                if (not is_post_step) & is_active & (tid == fx.Int32(0)):
                    st[fx.Int32(RS_HDR_LAST_ALGO)] = eff_regime
                    st[fx.Int32(RS_HDR_LAST_SBM_Q4)] = sbm_q4_i32
                    st[fx.Int32(7)] = step_before + fx.Int32(1)
            else:
                # Phase 1: optional standalone local_counts publish + LPLB / EMA-only update.
                if const_expr(phys_cnt_stride > 0):
                    if did_lplb_update:
                        if arg_local_counts != fx.Int64(0):
                            exp_t = ptr_buf_tensor(arg_expected, fx.Int32)
                            pub_ep = exp_t[fx.Int32(0)] + fx.Int32(1)
                            fx.barrier()
                            if tid == fx.Int32(0):
                                exp_t[fx.Int32(0)] = pub_ep
                            pub_slot = pub_ep & fx.Int32(15)
                            pub_base = ptr_buf_tensor(arg_p2p_phys, fx.Int64)[
                                fx.Int32(rank)
                            ] + fx.Int64(pub_slot * fx.Int32(phys_cnt_stride))
                            lc_t = ptr_buf_tensor(arg_local_counts, fx.Int32)
                            for e_pub in range(tid, fx.Int32(epr), fx.Int32(wg_size)):
                                e_pub = fx.Int32(e_pub)
                                comm_ops.store_i64_global_system_monotonic(
                                    pub_base + fx.Int64(e_pub) * fx.Int64(8),
                                    (fx.Int64(pub_ep) << fx.Int64(32))
                                    | (fx.Int64(lc_t[e_pub]) & fx.Int64(0xFFFFFFFF)),
                                )
                            fx.rocdl.s_waitcnt(vmcnt=0)
                            fx.barrier()
                        fast_eplb_update_device(
                            tid,
                            lds_work_i64,
                            arg_route_state,
                            npes=ws,
                            epr=epr,
                            arg_p2p_phys=arg_p2p_phys,
                            arg_expected=arg_expected,
                            phys_cnt_stride=phys_cnt_stride,
                            pb=wg_size,
                            slot_direct=slot_direct,
                            default_sbm=default_sbm,
                            arg_ema_only=ema_only_flag,
                            arg_num_passes=arg_num_passes,
                        )
                    elif (
                        (not is_post_step)
                        & (is_active | (l_state_pre != fx.Int32(MIG_IDLE)))
                        & (tid == fx.Int32(0))
                    ):
                        st[fx.Int32(RS_HDR_LAST_ALGO)] = eff_regime
                        st[fx.Int32(RS_HDR_LAST_SBM_Q4)] = sbm_q4_i32
                        st[fx.Int32(7)] = step_before + fx.Int32(1)
                elif (
                    (not is_post_step)
                    & (is_active | (l_state_pre != fx.Int32(MIG_IDLE)))
                    & (tid == fx.Int32(0))
                ):
                    st[fx.Int32(RS_HDR_LAST_ALGO)] = eff_regime
                    st[fx.Int32(RS_HDR_LAST_SBM_Q4)] = sbm_q4_i32
                    st[fx.Int32(7)] = step_before + fx.Int32(1)
                fx.barrier()

                l_state = lms[lms_off + fx.Int32(MIG_F_STATE)]
                l_commit_step = lms[lms_off + fx.Int32(MIG_F_COMMIT_STEP)]
                step_after = st[fx.Int32(7)]
                commit_ready = (l_state == fx.Int32(MIG_COPYING)) & (
                    step_after >= l_commit_step
                )

                if commit_ready:
                    _TRACED_COMMIT(
                        tid=tid,
                        dev_comm=dev_comm,
                        st=st,
                        lms=lms,
                        lms_off=lms_off,
                        lsig=lsig,
                        infl=infl,
                        tel=tel,
                        layer_id=layer_id,
                        rank=rank,
                        epr=epr,
                        queue_id=queue_id,
                    )
                else:
                    # Phase 3: deterministic election + drain_ack + direct SDMA submission.
                    t0_e = fx.Int64(0)
                    if tid == fx.Int32(0):
                        t0_e = memrealtime()
                    cfg = ptr_buf_tensor(arg_policy_cfg, fx.Int32)
                    min_ratio_num = cfg[fx.Int32(CFG_MIN_RATIO_NUM)]
                    min_ratio_den = cfg[fx.Int32(CFG_MIN_RATIO_DEN)]
                    commit_delay = cfg[fx.Int32(CFG_COMMIT_DELAY)]
                    skew_num = cfg[fx.Int32(CFG_SKEW_NUM)]
                    skew_den = cfg[fx.Int32(CFG_SKEW_DEN)]
                    min_skew_streak = cfg[fx.Int32(CFG_MIN_SKEW_STREAK)]
                    min_total_ema = cfg[fx.Int32(CFG_MIN_TOTAL_EMA)]
                    cooldown_steps = cfg[fx.Int32(CFG_COOLDOWN_STEPS)]
                    elect_interval = cfg[fx.Int32(CFG_ELECT_INTERVAL)]
                    max_inflight = cfg[fx.Int32(CFG_MAX_INFLIGHT)]
                    cur_inflight = infl[fx.Int32(0)]

                    can_elect = (
                        (did_lplb_update | post_allow_elect)
                        & (l_state == fx.Int32(MIG_IDLE))
                        & (cur_inflight < max_inflight)
                        & (elect_interval >= fx.Int32(1))
                        & (
                            post_allow_elect
                            | ((step_before % elect_interval) == fx.Int32(0))
                        )
                    )
                    if can_elect:
                        lg = ptr_buf_tensor(arg_layer_gate, fx.Int32)
                        lg_base = layer_id * fx.Int32(2)
                        in_cooldown = step_after < lg[lg_base + fx.Int32(1)]
                        if in_cooldown & (min_skew_streak >= fx.Int32(1)):
                            if tid == fx.Int32(0):
                                lg[lg_base] = fx.Int32(0)
                        else:
                            e_log = st[fx.Int32(0)]
                            max_rep = st[fx.Int32(1)]
                            lut_off = st[fx.Int32(2)]
                            l2p_off = st[fx.Int32(3)]
                            rcnt_off = st[fx.Int32(4)]
                            ema_off = st[fx.Int32(5)]
                            multi_off = ema_off + e_log
                            is_decode = eff_regime == fx.Int32(LPLB_ALGO_DECODE)
                            sbm_q4_64 = fx.Int64(sbm_q4_i32)

                            (
                                max_r,
                                max_rl,
                                min_r,
                                _min_rl,
                                total_ema,
                                total_raw_ema,
                            ) = _TRACED_RANK_LOADS(
                                tid=tid,
                                lane=lane,
                                wave_id=wave_id,
                                st=st,
                                e_log=e_log,
                                max_rep=max_rep,
                                lut_off=lut_off,
                                l2p_off=l2p_off,
                                rcnt_off=rcnt_off,
                                ema_off=ema_off,
                                is_decode=is_decode,
                                sbm_q4_64=sbm_q4_64,
                                lds_work_i32=lds_work_i32,
                                rwave_off=rwave_off,
                                rload_off=rload_off,
                                hot_red_off=hot_red_off,
                                ws=ws,
                                epr=epr,
                                wg_size=wg_size,
                                num_waves=num_waves,
                            )

                            ema_ok = total_raw_ema >= fx.Int64(min_total_ema)
                            skew_ok = (
                                (max_rl >= fx.Int64(0))
                                & (total_ema > fx.Int64(0))
                                & (
                                    max_rl * fx.Int64(ws) * fx.Int64(skew_den)
                                    >= total_ema * fx.Int64(skew_num)
                                )
                            )
                            # Dedicated streak_off LDS word avoids aliasing hot_red_off while other waves read.
                            if tid == fx.Int32(0):
                                upd_streak = (ema_ok & skew_ok).select(
                                    lg[lg_base] + fx.Int32(1), fx.Int32(0)
                                )
                                lg[lg_base] = upd_streak
                                _lds_store_i32(
                                    lds_work_i32 + fx.Int32(streak_off), upd_streak
                                )
                            fx.barrier()
                            new_streak = _lds_load_i32(
                                lds_work_i32 + fx.Int32(streak_off)
                            )

                            if (
                                ema_ok
                                & skew_ok
                                & (new_streak >= min_skew_streak)
                                & (max_r >= fx.Int32(0))
                            ):
                                (
                                    ratio_ok,
                                    hot_e,
                                    src_pid_best,
                                    vic_e,
                                    vic_rc,
                                    vic_pid,
                                    vic_pos,
                                ) = _TRACED_ELECT_DIRECT(
                                    tid=tid,
                                    lane=lane,
                                    wave_id=wave_id,
                                    st=st,
                                    e_log=e_log,
                                    max_rep=max_rep,
                                    lut_off=lut_off,
                                    l2p_off=l2p_off,
                                    rcnt_off=rcnt_off,
                                    ema_off=ema_off,
                                    is_decode=is_decode,
                                    sbm_q4_64=sbm_q4_64,
                                    max_r=max_r,
                                    max_rl=max_rl,
                                    total_ema=total_ema,
                                    min_ratio_num=min_ratio_num,
                                    min_ratio_den=min_ratio_den,
                                    lds_work_i32=lds_work_i32,
                                    rload_off=rload_off,
                                    hot_red_off=hot_red_off,
                                    vic_red_off=vic_red_off,
                                    ws=ws,
                                    epr=epr,
                                    wg_size=wg_size,
                                    num_waves=num_waves,
                                )
                                is_swap = fx.Int32(0)
                                if (
                                    (not ratio_ok)
                                    & (min_r >= fx.Int32(0))
                                    & (min_r != max_r)
                                ):
                                    (
                                        swap_ok,
                                        s_hot_e,
                                        s_src_pid,
                                        s_vic_e,
                                        s_vic_rc,
                                        s_vic_pid,
                                        s_vic_pos,
                                    ) = _TRACED_ELECT_SWAP(
                                        tid=tid,
                                        lane=lane,
                                        wave_id=wave_id,
                                        st=st,
                                        e_log=e_log,
                                        max_rep=max_rep,
                                        lut_off=lut_off,
                                        l2p_off=l2p_off,
                                        rcnt_off=rcnt_off,
                                        ema_off=ema_off,
                                        max_r=max_r,
                                        min_r=min_r,
                                        min_ratio_num=min_ratio_num,
                                        min_ratio_den=min_ratio_den,
                                        lds_work_i32=lds_work_i32,
                                        vm_red_off=vm_red_off,
                                        cold_red_off=cold_red_off,
                                        r1_red_off=r1_red_off,
                                        epr=epr,
                                        wg_size=wg_size,
                                        num_waves=num_waves,
                                    )
                                    if swap_ok:
                                        hot_e = s_hot_e
                                        src_pid_best = s_src_pid
                                        vic_e = s_vic_e
                                        vic_rc = s_vic_rc
                                        vic_pid = s_vic_pid
                                        vic_pos = s_vic_pos
                                        ratio_ok = fx.Int32(1) == fx.Int32(1)
                                        is_swap = fx.Int32(1)

                                if ratio_ok:
                                    sigs = ptr_buf_tensor(arg_sig_counts, fx.Int64)
                                    _TRACED_PUBLISH_SUBMIT(
                                        tid=tid,
                                        lane=lane,
                                        wave_id=wave_id,
                                        dev_comm=dev_comm,
                                        st=st,
                                        e_log=e_log,
                                        max_rep=max_rep,
                                        lut_off=lut_off,
                                        l2p_off=l2p_off,
                                        rcnt_off=rcnt_off,
                                        multi_off=multi_off,
                                        mig_seq_t=mig_seq_t,
                                        lms=lms,
                                        lms_off=lms_off,
                                        lsig=lsig,
                                        infl=infl,
                                        sigs=sigs,
                                        lg=lg,
                                        lg_base=lg_base,
                                        tel=tel,
                                        arg_peer_layer_ptrs=arg_peer_layer_ptrs,
                                        arg_peer_layer_strides=arg_peer_layer_strides,
                                        arg_p2p_drain_ack=arg_p2p_drain_ack,
                                        layer_id=layer_id,
                                        step_after=step_after,
                                        commit_delay=commit_delay,
                                        cooldown_steps=cooldown_steps,
                                        hot_e=hot_e,
                                        src_pid_best=src_pid_best,
                                        vic_e=vic_e,
                                        vic_rc=vic_rc,
                                        vic_pid=vic_pid,
                                        vic_pos=vic_pos,
                                        is_swap=is_swap,
                                        lds_work_i32=lds_work_i32,
                                        multi_cnt_off=multi_cnt_off,
                                        rank=rank,
                                        ws=ws,
                                        epr=epr,
                                        queue_id=queue_id,
                                        region_sizes=region_sizes,
                                        wg_size=wg_size,
                                        num_waves=num_waves,
                                    )

                    if tid == fx.Int32(0):
                        t1_e = memrealtime()
                        tel[fx.Int32(TEL_ELECT_CALLS)] = tel[
                            fx.Int32(TEL_ELECT_CALLS)
                        ] + fx.Int64(1)
                        tel[fx.Int32(TEL_ELECT_TICKS)] = tel[
                            fx.Int32(TEL_ELECT_TICKS)
                        ] + (t1_e - t0_e)

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        arg_route_state: fx.Int64,
        arg_p2p_phys: fx.Int64,
        arg_expected: fx.Int64,
        arg_mig_seq: fx.Int64,
        arg_layer_mig_state: fx.Int64,
        arg_layer_mig_sig: fx.Int64,
        arg_inflight_state: fx.Int64,
        arg_sig_counts: fx.Int64,
        arg_layer_gate: fx.Int64,
        arg_policy_cfg: fx.Int64,
        arg_peer_layer_ptrs: fx.Int64,
        arg_peer_layer_strides: fx.Int64,
        arg_p2p_drain_ack: fx.Int64,
        arg_telemetry: fx.Int64,
        layer_id: fx.Int32,
        arg_num_passes: fx.Int32,
        arg_route_in_ids: fx.Int64,
        arg_route_out_ids: fx.Int64,
        arg_route_state_cur: fx.Int64,
        route_n_total: fx.Int32,
        route_topk: fx.Int32,
        arg_local_counts: fx.Int64,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        _fused_direct(
            dev_comm,
            arg_route_state,
            arg_p2p_phys,
            arg_expected,
            arg_mig_seq,
            arg_layer_mig_state,
            arg_layer_mig_sig,
            arg_inflight_state,
            arg_sig_counts,
            arg_layer_gate,
            arg_policy_cfg,
            arg_peer_layer_ptrs,
            arg_peer_layer_strides,
            arg_p2p_drain_ack,
            arg_telemetry,
            layer_id,
            arg_num_passes,
            arg_route_in_ids,
            arg_route_out_ids,
            arg_route_state_cur,
            route_n_total,
            route_topk,
            arg_local_counts,
        ).launch(grid=(grid_x, 1, 1), block=(wg_size, 1, 1), stream=stream)

    return launch


def _extract_weight_tensors(weights) -> tuple[torch.Tensor, ...]:
    """Extract contiguous weight tensors from ``MegaMoeWeights`` or a tensor sequence."""
    if hasattr(weights, "w1") and hasattr(weights, "w2"):
        out = [weights.w1]
        if getattr(weights, "w1_scale", None) is not None:
            out.append(weights.w1_scale)
        out.append(weights.w2)
        if getattr(weights, "w2_scale", None) is not None:
            out.append(weights.w2_scale)
        return tuple(out)
    if isinstance(weights, (tuple, list)):
        return tuple(weights)
    raise TypeError(
        f"weights must be MegaMoeWeights or a sequence of tensors, got {type(weights).__name__}"
    )


def _publish_landed_copy_host(
    rs: RouteState, hot_logical: int, victim_pid: int, stream: torch.cuda.Stream
) -> None:
    """Publish a landed SDMA migration into ``rs`` on ``stream`` (exact match to Phase 2)."""
    with torch.cuda.stream(stream):
        rc_h = int(rs.buf[rs.rcnt_off + hot_logical].item())
        if rc_h < rs.max_replicas:
            h_l2p = rs.l2p_off + hot_logical * rs.max_replicas
            rs.buf[h_l2p + rc_h] = int(victim_pid)
            new_rc = rc_h + 1
            rs.buf[rs.rcnt_off + hot_logical] = new_rc
            h_lut = rs.lut_off + hot_logical * ROUTE_LUT_SLOTS
            reps = rs.buf[h_l2p : h_l2p + new_rc].detach().cpu().tolist()
            lut_vals = [
                reps[(s * new_rc) // ROUTE_LUT_SLOTS] for s in range(ROUTE_LUT_SLOTS)
            ]
            rs.buf[h_lut : h_lut + ROUTE_LUT_SLOTS].copy_(
                torch.tensor(lut_vals, dtype=torch.int32, device=rs.device)
            )
            if rc_h == 1:
                n_multi = int(rs.buf[6].item())
                rs.buf[rs.multi_off + n_multi] = int(hot_logical)
                rs.buf[6] = n_multi + 1


class AsyncEplb:
    """GPU-initiated zero-staging direct HIP IPC SDMA hot-expert migrator.

    Construct before :class:`MegaMoeOp` on the same communicator so CCO allocates
    ``>= queue_id + 1`` SDMA queues. :meth:`register_layer`, :meth:`set_policy`,
    :meth:`drain`, and :meth:`step_layer` are collective across all EP ranks.
    """

    def __init__(
        self,
        comm,
        *,
        world_size: int,
        epr: int,
        num_layers: int,
        expert_byte_sizes: Sequence[int] | None = None,
        queue_id: int = 2,
        device: torch.device | str | int | None = None,
        min_ratio_num: int = 5,
        min_ratio_den: int = 4,
        commit_delay: int = 2,
        skew_num: int = 5,
        skew_den: int = 4,
        min_skew_streak: int = 3,
        min_total_ema: int = 4096,
        cooldown_steps: int = 64,
        elect_interval: int = 1,
        max_inflight: int = 8,
        enabled: bool = True,
    ) -> None:
        if world_size < 2:
            raise ValueError(
                f"AsyncExpertMigrator requires world_size >= 2, got {world_size}"
            )
        if epr < 1 or num_layers < 1:
            raise ValueError(f"epr={epr} and num_layers={num_layers} must be >= 1")
        if queue_id < 0:
            raise ValueError(f"queue_id must be >= 0, got {queue_id}")

        self.comm = comm
        self.world_size = int(world_size)
        self.rank = int(comm.rank)
        self.epr = int(epr)
        self.num_layers = int(num_layers)
        self.queue_id = int(queue_id)
        self.device = (
            torch.device(f"cuda:{torch.cuda.current_device()}")
            if device is None
            else torch.device(device)
        )
        self._closed = False

        self.expert_byte_sizes: tuple[int, ...] | None = None
        self.num_regions: int = 0
        self.peer_layer_ptrs: torch.Tensor | None = None
        self.peer_layer_strides: torch.Tensor | None = None
        if expert_byte_sizes is not None:
            self._init_regions(tuple(int(b) for b in expert_byte_sizes))

        # Request >= queue_id + 1 SDMA queues on the shared communicator.
        reqs = CCODevCommRequirements()
        reqs.lsa_barrier_count = 1
        reqs.sdma_queue_count = max(3, self.queue_id + 1)
        reqs.gda_connection_type = GDA_CONNECTION_NONE
        self.weight_dev_comm = comm.create_dev_comm(reqs)
        if self.weight_dev_comm.lsa_size != self.world_size:
            got_lsa = self.weight_dev_comm.lsa_size
            self.weight_dev_comm.close()
            self.weight_dev_comm = None
            raise RuntimeError(
                f"AsyncExpertMigrator requires all {self.world_size} ranks in one LSA domain, "
                f"got lsa_size={got_lsa}"
            )
        if self.weight_dev_comm.sdma_num_queue <= self.queue_id:
            got_q = self.weight_dev_comm.sdma_num_queue
            self.weight_dev_comm.close()
            self.weight_dev_comm = None
            raise RuntimeError(
                f"Communicator only has {got_q} SDMA queues "
                f"(need > {self.queue_id}). Create AsyncExpertMigrator BEFORE MegaMoeOp."
            )

        # Symmetric metadata window: up to 8 HIP IPC handle records + 64B drain_ack
        # + 16-slot symmetric phys_cnt ring for one-kernel standalone (unfused MoE) callers.
        self._phys_cnt_stride = ((self.epr * 8 + 127) // 128) * 128
        self._phys_cnt_off = ((_IPC_META_BYTES + 127) // 128) * 128
        self._ipc_meta_mem = comm.alloc_mem(
            self._phys_cnt_off + 16 * self._phys_cnt_stride
        )
        self._ipc_meta_win = comm.register_window(
            self._ipc_meta_mem.ptr, self._ipc_meta_mem.size
        )
        from_gpu_ptr(
            self._ipc_meta_mem.ptr, (self._ipc_meta_mem.size,), torch.uint8
        ).zero_()
        self._ipc_meta_peers = peer_ptrs(
            self.weight_dev_comm, self._ipc_meta_mem.ptr, self.world_size
        )
        self._ipc_opened: dict[tuple[int, bytes], int] = {}
        self._drain_ack_peers = torch.tensor(
            [p + _DRAIN_ACK_OFFSET for p in self._ipc_meta_peers],
            dtype=torch.int64,
            device=self.device,
        )
        self._phys_cnt_peers = torch.tensor(
            [p + self._phys_cnt_off for p in self._ipc_meta_peers],
            dtype=torch.int64,
            device=self.device,
        )
        self._local_epoch = torch.zeros((1,), dtype=torch.int32, device=self.device)

        # Monotonic migration sequence counter (never reset by drain()!).
        self.mig_seq = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.layer_mig_state = torch.zeros(
            (self.num_layers, MIG_STATE_WORDS), dtype=torch.int32, device=self.device
        )
        self.layer_mig_sig = torch.zeros(
            (self.num_layers,), dtype=torch.int64, device=self.device
        )
        self.inflight_state = torch.zeros((4,), dtype=torch.int32, device=self.device)
        self.sig_counts = torch.zeros(
            (self.world_size, self.world_size), dtype=torch.int64, device=self.device
        )
        self.layer_gate_state = torch.zeros(
            (self.num_layers, 2), dtype=torch.int32, device=self.device
        )
        self.telemetry = torch.zeros(
            (TEL_WORDS,), dtype=torch.int64, device=self.device
        )
        self.policy_cfg = torch.zeros(
            (CFG_WORDS,), dtype=torch.int32, device=self.device
        )
        self._policy_cfg_host: list[int] = [0] * CFG_WORDS
        self._fused_kernels: dict[tuple[int, bool], object] = {}
        self._registered_layers: set[int] = set()
        self._registered_ptrs: dict[int, tuple[int, ...]] = {}
        self._registered_tensors: dict[int, tuple[torch.Tensor, ...]] = {}
        self._route_states: dict[int, RouteState] = {}
        self._max_registered_lid: int = -1
        self._defer_to_next_route: bool = False
        self._pending_fused: dict | None = None
        self._enabled_max_inflight: int = max(1, int(max_inflight))
        self.set_policy(
            min_ratio_num=min_ratio_num,
            min_ratio_den=min_ratio_den,
            commit_delay=commit_delay,
            skew_num=skew_num,
            skew_den=skew_den,
            min_skew_streak=min_skew_streak,
            min_total_ema=min_total_ema,
            cooldown_steps=cooldown_steps,
            elect_interval=elect_interval,
            max_inflight=max_inflight,
            enabled=enabled,
        )

    def _init_regions(self, sizes: tuple[int, ...]) -> None:
        if not sizes or len(sizes) > _MAX_REGIONS or any(b <= 0 for b in sizes):
            raise ValueError(
                f"expert_byte_sizes must have 1..{_MAX_REGIONS} positive sizes, got {sizes}"
            )
        self.expert_byte_sizes = sizes
        self.num_regions = len(sizes)
        self.peer_layer_ptrs = torch.zeros(
            (self.num_layers, self.world_size, self.num_regions),
            dtype=torch.int64,
            device=self.device,
        )
        self.peer_layer_strides = torch.zeros(
            (self.num_layers, self.world_size, self.num_regions),
            dtype=torch.int64,
            device=self.device,
        )

    def _has_inflight(self, lid: int, stream: torch.cuda.Stream | None = None) -> bool:
        st = self._stream(stream)
        self.flush_pending_fused(st)
        st.synchronize()
        return int(self.layer_mig_state[lid, MIG_F_STATE].item()) != MIG_IDLE

    def _bind_route_state(self, layer_id: int, rs: RouteState) -> None:
        self._check_open()
        lid = int(layer_id)
        if lid < 0 or lid >= self.num_layers:
            raise ValueError(f"layer_id {lid} out of range [0, {self.num_layers})")
        if lid in self._registered_layers and self._has_inflight(lid):
            raise RuntimeError(
                f"layer_id={lid} has an in-flight migration; call drain(layer_id={lid}) "
                f"before binding a new RouteState"
            )
        self._route_states[lid] = rs

    def set_policy(
        self,
        *,
        min_ratio_num: int | None = None,
        min_ratio_den: int | None = None,
        commit_delay: int | None = None,
        skew_num: int | None = None,
        skew_den: int | None = None,
        min_skew_streak: int | None = None,
        min_total_ema: int | None = None,
        cooldown_steps: int | None = None,
        elect_interval: int | None = None,
        max_inflight: int | None = None,
        enabled: bool | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Hot-swap GPU-side EPLB policy parameters without kernel recompilation.

        Pass ``enabled=False`` (or ``max_inflight=0``) to disable new EPLB migrations
        orthogonally from LPLB while allowing any in-flight migrations to commit gracefully.

        Collective across all EP ranks on the forward ``stream``.
        """
        self._check_open()
        cfg = list(self._policy_cfg_host)
        for idx, val in (
            (CFG_MIN_RATIO_NUM, min_ratio_num),
            (CFG_MIN_RATIO_DEN, min_ratio_den),
            (CFG_COMMIT_DELAY, commit_delay),
            (CFG_SKEW_NUM, skew_num),
            (CFG_SKEW_DEN, skew_den),
            (CFG_MIN_SKEW_STREAK, min_skew_streak),
            (CFG_MIN_TOTAL_EMA, min_total_ema),
            (CFG_COOLDOWN_STEPS, cooldown_steps),
            (CFG_ELECT_INTERVAL, elect_interval),
            (CFG_MAX_INFLIGHT, max_inflight),
        ):
            if val is not None:
                cfg[idx] = int(val)
        if cfg[CFG_MAX_INFLIGHT] < 0:
            raise ValueError(f"max_inflight must be >= 0, got {cfg[CFG_MAX_INFLIGHT]}")
        if cfg[CFG_MAX_INFLIGHT] > 0:
            self._enabled_max_inflight = cfg[CFG_MAX_INFLIGHT]
        if enabled is not None:
            cfg[CFG_MAX_INFLIGHT] = self._enabled_max_inflight if enabled else 0
        if cfg[CFG_MIN_RATIO_DEN] <= 0 or cfg[CFG_SKEW_DEN] <= 0:
            raise ValueError("min_ratio_den and skew_den must be > 0")
        if cfg[CFG_COMMIT_DELAY] < 1:
            raise ValueError(f"commit_delay must be >= 1, got {cfg[CFG_COMMIT_DELAY]}")
        if cfg[CFG_ELECT_INTERVAL] < 1:
            raise ValueError(
                f"elect_interval must be >= 1, got {cfg[CFG_ELECT_INTERVAL]}"
            )
        self._policy_cfg_host = cfg
        st = self._stream(stream)
        self.flush_pending_fused(st)
        with torch.cuda.stream(st):
            self.policy_cfg.copy_(
                torch.tensor(cfg, dtype=torch.int32, device=self.device)
            )

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("AsyncEplb has been closed")

    def _stream(self, stream: torch.cuda.Stream | None) -> torch.cuda.Stream:
        return torch.cuda.current_stream(self.device) if stream is None else stream

    def _validate_layer_id(self, layer_id: int) -> int:
        lid = int(layer_id)
        if lid < 0 or lid >= self.num_layers:
            raise ValueError(f"layer_id {lid} out of range [0, {self.num_layers})")
        if lid not in self._registered_layers:
            raise ValueError(
                f"layer_id {lid} is not registered; call register_layer({lid}, weights) first"
            )
        return lid

    def _validate_layer_weights(self, layer_id: int, expert_weights) -> int:
        lid = self._validate_layer_id(layer_id)
        got = tuple(int(t.data_ptr()) for t in _extract_weight_tensors(expert_weights))
        if got != self._registered_ptrs[lid]:
            raise ValueError(
                f"expert_weights pointers for layer_id={lid} do not match the weights "
                f"registered via register_layer({lid}, ...)"
            )
        return lid

    def drain(
        self,
        layer_id: int | None = None,
        *,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Drain in-flight SDMA migrations and publish any landed copies to bound RouteStates.

        Collective when any migration is in flight. Keeps ``mig_seq`` monotonic so subsequent
        migrations after ``drain()`` still wait for remote ``drain_ack`` retirement.
        """
        if self._closed:
            return
        if layer_id is not None:
            lid = int(layer_id)
            if lid < 0 or lid >= self.num_layers:
                raise ValueError(f"layer_id {lid} out of range [0, {self.num_layers})")
            target_lids = [lid]
        else:
            target_lids = list(range(self.num_layers))

        st = self._stream(stream)
        self.flush_pending_fused(st)
        st.synchronize()

        active_lids = [
            l_i
            for l_i in target_lids
            if int(self.layer_mig_state[l_i, MIG_F_STATE].item()) != MIG_IDLE
        ]
        if not active_lids:
            return

        exe = _build_drain_sdma_kernel(self.rank, self.world_size, self.queue_id)
        _run_compiled(
            exe,
            fx.Int64(self.weight_dev_comm.ptr),
            fx.Int64(self.sig_counts.data_ptr()),
            fx.Stream(st.cuda_stream),
        )
        st.synchronize()
        self.comm.barrier()

        # Publish every landed migration into its bound RouteState so no slot is lost.
        for l_i in active_lids:
            rs = self._route_states.get(l_i)
            if rs is not None:
                row = self.layer_mig_state[l_i].detach().cpu().tolist()
                hot_e = int(row[MIG_F_HOT_LOGICAL])
                victim_pid = int(row[MIG_F_DST_RANK]) * self.epr + int(
                    row[MIG_F_VICTIM_SLOT]
                )
                _publish_landed_copy_host(rs, hot_e, victim_pid, st)
            with torch.cuda.stream(st):
                self.layer_mig_state[l_i].zero_()
                self.layer_mig_sig[l_i].zero_()

        with torch.cuda.stream(st):
            rem = int((self.layer_mig_state[:, MIG_F_STATE] != MIG_IDLE).sum().item())
            self.inflight_state[0] = rem
        st.synchronize()
        self.comm.barrier()

    def register_layer(
        self,
        layer_id: int,
        weights,
        *,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Register local weights (``MegaMoeWeights`` or tensor sequence) and exchange HIP IPC handles.

        Collective across all EP ranks. Computes ``expert_byte_sizes`` automatically on first
        call if omitted at construction.

        Raises :class:`RuntimeError` if a migration is in flight on ``layer_id``. When reloading
        weights on an existing layer, call in order: ``drain(layer_id=lid)`` -> ``rs.placement()``
        -> build weights for that placement -> ``register_layer(lid, weights)``.
        """
        self._check_open()
        lid = int(layer_id)
        if lid < 0 or lid >= self.num_layers:
            raise ValueError(f"layer_id {lid} out of range [0, {self.num_layers})")

        if lid in self._registered_layers and self._has_inflight(lid, stream=stream):
            raise RuntimeError(
                f"layer_id={lid} has an in-flight migration; call drain(layer_id={lid}), "
                f"read placement(), build the new weights, then call register_layer({lid}, weights)"
            )

        reg_tensors = _extract_weight_tensors(weights)
        if not reg_tensors:
            raise ValueError(f"register_layer({lid}) received no tensors")

        for idx, t in enumerate(reg_tensors):
            if not isinstance(t, torch.Tensor):
                raise TypeError(
                    f"region[{idx}] must be a torch.Tensor, got {type(t).__name__}"
                )
            if not t.is_cuda or t.device != self.device:
                raise ValueError(
                    f"region[{idx}] must be on {self.device}, got {t.device}"
                )
            if not t.is_contiguous():
                raise ValueError(f"region[{idx}] must be contiguous")
            total_b = int(t.numel()) * int(t.element_size())
            if total_b <= 0 or (total_b % self.epr) != 0:
                raise ValueError(
                    f"region[{idx}] byte size {total_b} must be positive and divisible by epr={self.epr}"
                )

        inferred = tuple(
            int(t.numel()) * int(t.element_size()) // self.epr for t in reg_tensors
        )
        if self.expert_byte_sizes is None:
            self._init_regions(inferred)
        elif inferred != self.expert_byte_sizes:
            raise ValueError(
                f"register_layer({lid}) expert_byte_sizes {inferred} != {self.expert_byte_sizes}"
            )

        assert self.peer_layer_ptrs is not None and self.peer_layer_strides is not None
        ptrs = [int(t.data_ptr()) for t in reg_tensors]
        strides = list(self.expert_byte_sizes)
        n_reg = self.num_regions

        local_buf = bytearray(n_reg * _IPC_META_REC_BYTES)
        for k in range(n_reg):
            hb, off_b = _hip_ipc_export(ptrs[k])
            rec = hb + struct.pack("<QQ", off_b, strides[k])
            local_buf[k * _IPC_META_REC_BYTES : (k + 1) * _IPC_META_REC_BYTES] = rec
        local_dev = from_gpu_ptr(
            self._ipc_meta_mem.ptr, (n_reg * _IPC_META_REC_BYTES,), torch.uint8
        )
        local_dev.copy_(torch.frombuffer(local_buf, dtype=torch.uint8).to(self.device))
        torch.cuda.synchronize(self.device)
        self.comm.barrier()

        peer_ptrs_cpu = [[0] * n_reg for _ in range(self.world_size)]
        peer_strides_cpu = [[0] * n_reg for _ in range(self.world_size)]
        for r in range(self.world_size):
            if r == self.rank:
                for k in range(n_reg):
                    peer_ptrs_cpu[r][k] = ptrs[k]
                    peer_strides_cpu[r][k] = strides[k]
            else:
                peer_dev = from_gpu_ptr(
                    self._ipc_meta_peers[r],
                    (n_reg * _IPC_META_REC_BYTES,),
                    torch.uint8,
                )
                raw = bytes(peer_dev.cpu().tolist())
                for k in range(n_reg):
                    rec = raw[k * _IPC_META_REC_BYTES : (k + 1) * _IPC_META_REC_BYTES]
                    hb = rec[:_HIP_IPC_HANDLE_BYTES]
                    off_b, st_b = struct.unpack("<QQ", rec[_HIP_IPC_HANDLE_BYTES:])
                    key = (r, hb)
                    base_va = self._ipc_opened.get(key)
                    if base_va is None:
                        base_va = _hip_ipc_open(hb)
                        self._ipc_opened[key] = base_va
                    peer_ptrs_cpu[r][k] = base_va + off_b
                    peer_strides_cpu[r][k] = st_b
        self.comm.barrier()
        self.peer_layer_ptrs[lid].copy_(
            torch.tensor(peer_ptrs_cpu, dtype=torch.int64, device=self.device)
        )
        self.peer_layer_strides[lid].copy_(
            torch.tensor(peer_strides_cpu, dtype=torch.int64, device=self.device)
        )
        self._registered_layers.add(lid)
        self._registered_ptrs[lid] = tuple(ptrs)
        self._registered_tensors[lid] = reg_tensors
        if lid > self._max_registered_lid:
            self._max_registered_lid = lid

    def set_defer_to_next_route(self, enabled: bool = True) -> None:
        """Merge non-final layer ``L-1``'s fused step (WG 0) into layer ``L``'s route launch."""
        self._check_open()
        self.flush_pending_fused()
        self._defer_to_next_route = bool(enabled)

    def has_pending_fused(self) -> bool:
        return self._pending_fused is not None

    def flush_pending_fused(self, stream: torch.cuda.Stream | None = None) -> None:
        """Execute any deferred previous-layer fused LPLB+EPLB step standalone."""
        if self._pending_fused is None:
            return
        pending, self._pending_fused = self._pending_fused, None
        self._launch_fused_raw(**pending, stream=stream)

    def launch_fused_with_route(
        self,
        logical_ids: torch.Tensor,
        cur_route_state: RouteState,
        *,
        out: torch.Tensor | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """Run deferred ``_fused_direct(L-1)`` (WG 0) alongside ``fast_eplb_route(L)`` (WG 1..G)."""
        if (
            logical_ids.ndim != 2
            or logical_ids.dtype != torch.int32
            or not logical_ids.is_contiguous()
        ):
            raise ValueError("logical_ids must be a contiguous 2D int32 tensor [T, K]")
        if not isinstance(cur_route_state, RouteState):
            raise TypeError(
                f"cur_route_state must be a RouteState, got {type(cur_route_state).__name__}"
            )
        if out is None:
            out = torch.empty_like(logical_ids)
        if self._pending_fused is None:
            from .route_state import fast_eplb_route

            return fast_eplb_route(
                logical_ids, cur_route_state, rank=self.rank, out=out, stream=stream
            )
        pending, self._pending_fused = self._pending_fused, None
        tokens, topk = int(logical_ids.shape[0]), int(logical_ids.shape[1])
        n_total = tokens * topk
        self._launch_fused_raw(
            **pending,
            route_in_ptr=logical_ids.data_ptr() if n_total > 0 else 0,
            route_out_ptr=out.data_ptr() if n_total > 0 else 0,
            route_state_cur_ptr=cur_route_state.data_ptr() if n_total > 0 else 0,
            route_n_total=n_total,
            route_topk=max(topk, 1),
            grid_x=1 + ((n_total + 255) // 256 if n_total > 0 else 0),
            stream=stream,
        )
        return out

    def _get_fused_kernel(
        self, phys_cnt_stride: int, slot_direct: bool, default_sbm: int = 64
    ):
        if self.expert_byte_sizes is None:
            raise RuntimeError("Call register_layer() before compiling EPLB kernels")
        key = (int(phys_cnt_stride), bool(slot_direct), int(default_sbm))
        exe = self._fused_kernels.get(key)
        if exe is None:
            exe = _build_fused_lplb_eplb_direct_kernel(
                self.rank,
                self.world_size,
                self.epr,
                self.queue_id,
                self.expert_byte_sizes,
                int(phys_cnt_stride),
                bool(slot_direct),
                int(default_sbm),
            )
            self._fused_kernels[key] = exe
        return exe

    def _warmup_fused(
        self,
        *,
        phys_cnt_stride: int,
        slot_direct: bool,
        p2p_phys_cnt_ptr: int,
        expected_ptr: int,
        default_sbm: int = 64,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Compile and dry-run the fused kernel as a side-effect-free no-op."""
        self._check_open()
        assert self.peer_layer_ptrs is not None and self.peer_layer_strides is not None
        st = self._stream(stream)
        scratch_rs = make_route_state(
            torch.zeros((1, 1), dtype=torch.int32, device=self.device),
            torch.ones((1,), dtype=torch.int32, device=self.device),
            world_size=self.world_size,
            num_physical_experts=self.world_size * self.epr,
            policy=LplbPolicy(algo="off"),
        )
        scratch_seq = torch.zeros((1,), dtype=torch.int32, device=self.device)
        scratch_lms = torch.full(
            (self.num_layers, MIG_STATE_WORDS),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        scratch_lsig = torch.zeros(
            (self.num_layers,), dtype=torch.int64, device=self.device
        )
        scratch_infl = torch.zeros((4,), dtype=torch.int32, device=self.device)
        scratch_sig = torch.zeros(
            (self.world_size, self.world_size), dtype=torch.int64, device=self.device
        )
        scratch_lg = torch.zeros(
            (self.num_layers, 2), dtype=torch.int32, device=self.device
        )
        scratch_tel = torch.zeros((TEL_WORDS,), dtype=torch.int64, device=self.device)
        scratch_cfg = torch.zeros((CFG_WORDS,), dtype=torch.int32, device=self.device)
        exe = self._get_fused_kernel(phys_cnt_stride, slot_direct, default_sbm)
        _run_compiled(
            exe,
            fx.Int64(self.weight_dev_comm.ptr),
            fx.Int64(scratch_rs.data_ptr()),
            fx.Int64(p2p_phys_cnt_ptr),
            fx.Int64(expected_ptr),
            fx.Int64(scratch_seq.data_ptr()),
            fx.Int64(scratch_lms.data_ptr()),
            fx.Int64(scratch_lsig.data_ptr()),
            fx.Int64(scratch_infl.data_ptr()),
            fx.Int64(scratch_sig.data_ptr()),
            fx.Int64(scratch_lg.data_ptr()),
            fx.Int64(scratch_cfg.data_ptr()),
            fx.Int64(self.peer_layer_ptrs.data_ptr()),
            fx.Int64(self.peer_layer_strides.data_ptr()),
            fx.Int64(self._drain_ack_peers.data_ptr()),
            fx.Int64(scratch_tel.data_ptr()),
            fx.Int32(0),
            fx.Int32(1),
            fx.Int64(0),
            fx.Int64(0),
            fx.Int64(0),
            fx.Int32(0),
            fx.Int32(1),
            fx.Int64(0),
            fx.Int32(1),
            fx.Stream(st.cuda_stream),
        )

    def warmup_standalone(self, stream: torch.cuda.Stream | None = None) -> None:
        """Pre-compile the one-kernel standalone (unfused MoE) ``local_counts`` path."""
        self._warmup_fused(
            phys_cnt_stride=self._phys_cnt_stride,
            slot_direct=True,
            p2p_phys_cnt_ptr=self._phys_cnt_peers.data_ptr(),
            expected_ptr=self._local_epoch.data_ptr(),
            stream=stream,
        )

    def step_standalone(
        self,
        route_state: RouteState,
        local_counts: torch.Tensor,
        *,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Run one-kernel standalone ``local_counts`` publish + LPLB + Async SDMA EPLB step."""
        self._launch_fused_step(
            route_state,
            local_counts=local_counts,
            stream=stream,
        )

    def warmup_post_step(self, stream: torch.cuda.Stream | None = None) -> None:
        """Pre-compile the post-step EPLB-only kernel before CUDA Graph capture."""
        self._warmup_fused(
            phys_cnt_stride=0,
            slot_direct=False,
            p2p_phys_cnt_ptr=0,
            expected_ptr=0,
            stream=stream,
        )

    def step_layer(
        self,
        route_state: RouteState,
        *,
        allow_elect: bool = True,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Run one post-step Async SDMA EPLB tick outside CUDA Graphs."""
        self._check_open()
        if not isinstance(route_state, RouteState):
            raise TypeError(
                f"route_state must be a RouteState, got {type(route_state).__name__}"
            )
        if route_state.layer_id is None:
            raise ValueError("route_state must have a bound layer_id")
        lid = self._validate_layer_id(route_state.layer_id)
        if self._route_states.get(lid) is None:
            self._route_states[lid] = route_state
        self.flush_pending_fused(stream)
        self._launch_fused_raw(
            route_state,
            layer_id=lid,
            p2p_phys_cnt_ptr=0,
            expected_ptr=0,
            phys_cnt_stride=0,
            slot_direct=False,
            default_sbm=64,
            num_passes=0 if allow_elect else -1,
            stream=stream,
        )

    def _launch_fused_step(
        self,
        route_state: RouteState,
        *,
        layer_id: int | None = None,
        p2p_phys_cnt_ptr: int = 0,
        expected_ptr: int = 0,
        phys_cnt_stride: int = 0,
        slot_direct: bool = True,
        local_counts: torch.Tensor | None = None,
        default_sbm: int = 64,
        num_passes: int = 1,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Launch the single 1-WG fused LPLB + Async SDMA EPLB kernel."""
        self._check_open()
        raw_lid = route_state.layer_id if layer_id is None else layer_id
        if raw_lid is None:
            raise ValueError("route_state must have a bound layer_id")
        lid = self._validate_layer_id(raw_lid)
        if self._route_states.get(lid) is None:
            self._route_states[lid] = route_state
        self.flush_pending_fused(stream)
        local_counts_ptr = 0
        if local_counts is not None:
            if (
                local_counts.dtype != torch.int32
                or not local_counts.is_contiguous()
                or local_counts.numel() < self.epr
                or local_counts.device != self.device
            ):
                raise ValueError(
                    f"local_counts must be contiguous int32[{self.epr}] on {self.device}"
                )
            p2p_phys_cnt_ptr = self._phys_cnt_peers.data_ptr()
            expected_ptr = self._local_epoch.data_ptr()
            phys_cnt_stride = self._phys_cnt_stride
            slot_direct = True
            local_counts_ptr = local_counts.data_ptr()
        kw = dict(
            route_state=route_state,
            layer_id=lid,
            p2p_phys_cnt_ptr=p2p_phys_cnt_ptr,
            expected_ptr=expected_ptr,
            phys_cnt_stride=phys_cnt_stride,
            slot_direct=slot_direct,
            default_sbm=int(default_sbm),
            num_passes=int(num_passes),
            local_counts_ptr=local_counts_ptr,
        )
        last_lid = (
            self._max_registered_lid
            if self._max_registered_lid >= 0
            else (self.num_layers - 1)
        )
        if self._defer_to_next_route and last_lid > 0 and lid < last_lid:
            self._pending_fused = kw
            return
        self._launch_fused_raw(**kw, stream=stream)

    def _launch_fused_raw(
        self,
        route_state: RouteState,
        *,
        layer_id: int,
        p2p_phys_cnt_ptr: int,
        expected_ptr: int,
        phys_cnt_stride: int,
        slot_direct: bool,
        default_sbm: int,
        num_passes: int,
        local_counts_ptr: int = 0,
        route_in_ptr: int = 0,
        route_out_ptr: int = 0,
        route_state_cur_ptr: int = 0,
        route_n_total: int = 0,
        route_topk: int = 1,
        grid_x: int = 1,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        assert self.peer_layer_ptrs is not None and self.peer_layer_strides is not None
        st = self._stream(stream)
        exe = self._get_fused_kernel(phys_cnt_stride, slot_direct, default_sbm)
        _run_compiled(
            exe,
            fx.Int64(self.weight_dev_comm.ptr),
            fx.Int64(route_state.data_ptr()),
            fx.Int64(p2p_phys_cnt_ptr),
            fx.Int64(expected_ptr),
            fx.Int64(self.mig_seq.data_ptr()),
            fx.Int64(self.layer_mig_state.data_ptr()),
            fx.Int64(self.layer_mig_sig.data_ptr()),
            fx.Int64(self.inflight_state.data_ptr()),
            fx.Int64(self.sig_counts.data_ptr()),
            fx.Int64(self.layer_gate_state.data_ptr()),
            fx.Int64(self.policy_cfg.data_ptr()),
            fx.Int64(self.peer_layer_ptrs.data_ptr()),
            fx.Int64(self.peer_layer_strides.data_ptr()),
            fx.Int64(self._drain_ack_peers.data_ptr()),
            fx.Int64(self.telemetry.data_ptr()),
            fx.Int32(layer_id),
            fx.Int32(int(num_passes)),
            fx.Int64(route_in_ptr),
            fx.Int64(route_out_ptr),
            fx.Int64(route_state_cur_ptr),
            fx.Int32(int(route_n_total)),
            fx.Int32(int(route_topk)),
            fx.Int64(local_counts_ptr),
            fx.Int32(int(grid_x)),
            fx.Stream(st.cuda_stream),
        )

    def snapshot_telemetry(self) -> dict[str, float]:
        """Read GPU telemetry counters (100 MHz memrealtime -> microseconds)."""
        t = self.telemetry.detach().cpu().tolist()
        tick_us = 0.01
        elect_calls = max(1, int(t[TEL_ELECT_CALLS]))
        submit_active = max(1, int(t[TEL_SUBMIT_ACTIVE]))
        commit_active = max(1, int(t[TEL_COMMIT_ACTIVE]))
        return {
            "elect_calls": int(t[TEL_ELECT_CALLS]),
            "elections_ok": int(t[TEL_ELECTIONS_OK]),
            "recycle_swaps": int(t[TEL_SWAPS]),
            "elect_total_us": t[TEL_ELECT_TICKS] * tick_us,
            "elect_avg_us": (t[TEL_ELECT_TICKS] * tick_us) / elect_calls,
            "submit_active": int(t[TEL_SUBMIT_ACTIVE]),
            "submit_total_us": t[TEL_SUBMIT_TICKS] * tick_us,
            "submit_active_avg_us": (
                (t[TEL_SUBMIT_TICKS] * tick_us) / submit_active
                if t[TEL_SUBMIT_ACTIVE]
                else 0.0
            ),
            "commit_active": int(t[TEL_COMMIT_ACTIVE]),
            "commit_wait_total_us": t[TEL_COMMIT_WAIT_TICKS] * tick_us,
            "commit_wait_avg_us": (
                (t[TEL_COMMIT_WAIT_TICKS] * tick_us) / commit_active
                if t[TEL_COMMIT_ACTIVE]
                else 0.0
            ),
            "total_eplb_gpu_us": (
                t[TEL_ELECT_TICKS] + t[TEL_SUBMIT_TICKS] + t[TEL_COMMIT_WAIT_TICKS]
            )
            * tick_us,
        }

    def close(self) -> None:
        """Drain in-flight SDMA transfers and release HIP IPC handles and CCO resources."""
        if self._closed:
            return
        # Do not unmap peer IPC handles if drain() fails while a copy may still be running.
        self.drain()
        self._closed = True
        for base_va in self._ipc_opened.values():
            try:
                _hip_ipc_close(base_va)
            except Exception:
                pass
        self._ipc_opened.clear()
        self._registered_tensors.clear()
        self._registered_ptrs.clear()
        self._registered_layers.clear()
        self._route_states.clear()
        if self._ipc_meta_win is not None:
            self._ipc_meta_win.close()
            self._ipc_meta_win = None
        if self._ipc_meta_mem is not None:
            self._ipc_meta_mem.close()
            self._ipc_meta_mem = None
        if self.weight_dev_comm is not None:
            self.weight_dev_comm.close()
            self.weight_dev_comm = None

    def __enter__(self) -> "AsyncEplb":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# Backward-compatible alias.
AsyncExpertMigrator = AsyncEplb
