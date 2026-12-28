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
"""Asynchronous GPU-initiated SDMA hot-expert weight migration for ``MegaMoeOp``.

Implements a strictly asynchronous, decoupled, CUDA-Graph-capture-safe GPU FSM
(``IDLE=0 -> QUIESCED=1 -> COPYING=2 -> IDLE=0``) using Path 1:

* A tiny 2-slot symmetric CCO VMM staging window (~36 MiB/GPU for DeepSeek-V4.1-Flash
  MXFP4) registered via ``comm.register_window`` so peers can write to it over xGMI.
* ``cco.Sdma.put_ptr`` reads directly from unregistered local PyTorch weight VAs
  (``w1``, ``w1_scale``, ``w2``, ``w2_scale``) on a dedicated SDMA queue
  (default ``queue_id=2`` so ``q=0, 1`` stay isolated for ``MegaMoeOp`` dispatch/combine).
* All state transitions, election, SDMA submission, signal wait, HBM3E weight copy, and
  ``route_state`` publication happen on GPU with zero ``.item()`` calls and zero host sync.

Note on communicator queue freezing:
    CCO fixes ``sdma_num_queue`` on the first ``comm.create_dev_comm(reqs)`` call that
    requests SDMA queues. Create ``AsyncExpertMigrator`` (or an initial dev_comm with
    ``sdma_queue_count >= queue_id + 1``) BEFORE constructing ``MegaMoeOp``, which
    requests ``sdma_queue_count = 2``.
"""


import ctypes
import functools
import struct
from typing import Sequence

import torch

from mori.cco import CCODevCommRequirements, GDA_CONNECTION_NONE
from mori.tensor_utils import from_gpu_ptr

from ._vendor import comm_ops
from ._vendor.tensor_shim import (
    _run_compiled,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)
from .device import FROM_MEMORY, align, memrealtime, uniform_i32, uniform_i64
from .route_state import (
    LPLB_ALGO_DECODE,
    LPLB_ALGO_OFF,
    ROUTE_LUT_SLOTS,
    ROUTE_STATE_HDR,
    fast_eplb_update_device,
)
from .small import peer_ptrs

MIG_IDLE = 0
MIG_QUIESCED = 1
MIG_COPYING = 2

# mig_state int32[16] layout:
#   [0]  state           (0=IDLE, 1=QUIESCED, 2=COPYING)
#   [1]  layer_id
#   [2]  hot_logical
#   [3]  src_rank
#   [4]  src_slot
#   [5]  dst_rank
#   [6]  victim_slot
#   [7]  commit_step
#   [8]  sig_expected    (low 32 bits; full int64 lives in sig_counts[src_rank, dst_rank])
#   [9]  staging_slot    (0 or 1, double-buffered)
#   [10] victim_logical
#   [11] copy_active     (internal handoff between commit_wait and commit_copy_publish)
#   [12] wg_done         (internal atomic WG arrival counter in commit_copy_publish)
#   [13] mig_seq         (monotonic migration counter; staging_slot = (mig_seq - 1) & 1)
#   [14] skew_streak     (consecutive severe-skew observations; resets on balanced step)
#   [15] cooldown_until  (earliest step_cnt allowed for next migration)
MIG_STATE_WORDS = 16
MIG_F_STATE = 0
MIG_F_LAYER_ID = 1
MIG_F_HOT_LOGICAL = 2
MIG_F_SRC_RANK = 3
MIG_F_SRC_SLOT = 4
MIG_F_DST_RANK = 5
MIG_F_VICTIM_SLOT = 6
MIG_F_COMMIT_STEP = 7
MIG_F_SIG_EXPECTED = 8
MIG_F_STAGING_SLOT = 9
MIG_F_VICTIM_LOGICAL = 10
MIG_F_COPY_ACTIVE = 11
MIG_F_WG_DONE = 12
MIG_F_SEQ = 13
MIG_F_SKEW_STREAK = 14
MIG_F_COOLDOWN_UNTIL = 15

# telemetry int64[12] layout (100 MHz memrealtime ticks = 10 ns/tick):
TEL_WORDS = 12
TEL_ELECT_CALLS = 0
TEL_ELECT_TICKS = 1
TEL_ELECTIONS_OK = 2
TEL_SUBMIT_CALLS = 3
TEL_SUBMIT_ACTIVE = 4
TEL_SUBMIT_TICKS = 5
TEL_SUBMIT_ACTIVE_TICKS = 6
TEL_COMMIT_CALLS = 7
TEL_COMMIT_ACTIVE = 8
TEL_COMMIT_WAIT_TICKS = 9
TEL_COMMIT_COPY_TICKS = 10
TEL_COMMIT_NOOP_TICKS = 11

# Device-resident EPLB policy config int32[16] (hot-swappable via set_policy(), CUDA-Graph safe):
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

_STAGING_ALIGN = 256
_COPY_WGS = 128
_FUSED_COPY_WGS = 64
_COPY_THREADS = 256


_HIP_IPC_HANDLE_BYTES = 64
_IPC_META_REC_BYTES = 80  # 64B hipIpcMemHandle_t + 8B offset + 8B stride
_HIP_LIB = None


class _HipIpcMemHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_ubyte * _HIP_IPC_HANDLE_BYTES)]


def _get_hip_lib():
    global _HIP_LIB
    if _HIP_LIB is None:
        lib = ctypes.CDLL("libamdhip64.so")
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
    """Export raw 64-byte hipIpcMemHandle_t of underlying hipMalloc base + byte offset."""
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
    """Open peer hipIpcMemHandle_t with hipIpcMemLazyEnablePeerAccess (1)."""
    lib = _get_hip_lib()
    h = _HipIpcMemHandle()
    ctypes.memmove(ctypes.byref(h), handle_bytes, _HIP_IPC_HANDLE_BYTES)
    pbase = ctypes.c_void_p()
    rc = lib.hipIpcOpenMemHandle(ctypes.byref(pbase), h, 1)
    if rc != 0:
        raise RuntimeError(f"hipIpcOpenMemHandle failed with hipError={rc}")
    return int(pbase.value)


def _hip_ipc_close(base_va: int) -> None:
    lib = _get_hip_lib()
    lib.hipIpcCloseMemHandle(ctypes.c_void_p(base_va))


@functools.cache
def _build_quiesce_slot_kernel(world_size: int, epr: int):
    """1-WG kernel: quiesce a caller-specified victim slot and transition IDLE -> QUIESCED."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr

    @flyc.kernel(
        name=f"eplb_mig_quiesce_w{world_size}_e{epr}",
        known_block_size=[64, 1, 1],
    )
    def _quiesce(
        arg_route_state: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_sig_counts: fx.Int64,
        layer_id: fx.Int32,
        hot_logical: fx.Int32,
        victim_logical: fx.Int32,
        src_rank: fx.Int32,
        src_slot: fx.Int32,
        dst_rank: fx.Int32,
        victim_slot: fx.Int32,
        commit_step: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        if tid == fx.Int32(0):
            ms = ptr_buf_tensor(arg_mig_state, fx.Int32)
            state = ms[fx.Int32(MIG_F_STATE)]
            ranks_ok = (
                (src_rank != dst_rank)
                & (src_rank >= fx.Int32(0))
                & (src_rank < fx.Int32(world_size))
                & (dst_rank >= fx.Int32(0))
                & (dst_rank < fx.Int32(world_size))
                & (src_slot >= fx.Int32(0))
                & (src_slot < fx.Int32(epr))
                & (victim_slot >= fx.Int32(0))
                & (victim_slot < fx.Int32(epr))
                & (hot_logical != victim_logical)
            )
            if (state == fx.Int32(MIG_IDLE)) & ranks_ok:
                st = ptr_buf_tensor(arg_route_state, fx.Int32)
                e_log = st[fx.Int32(0)]
                max_rep = st[fx.Int32(1)]
                lut_off = st[fx.Int32(2)]
                l2p_off = st[fx.Int32(3)]
                rcnt_off = st[fx.Int32(4)]
                ema_off = st[fx.Int32(5)]
                multi_off = ema_off + e_log

                bounds_ok = (
                    (hot_logical >= fx.Int32(0))
                    & (hot_logical < e_log)
                    & (victim_logical >= fx.Int32(0))
                    & (victim_logical < e_log)
                )
                if bounds_ok:
                    rc_v = st[rcnt_off + victim_logical]
                    rc_h = st[rcnt_off + hot_logical]
                    if (rc_v >= fx.Int32(2)) & (rc_h < max_rep):
                        victim_pid = dst_rank * fx.Int32(epr) + victim_slot
                        v_l2p_base = l2p_off + victim_logical * max_rep
                        found_pos = fx.Int32(-1)
                        for r in range(fx.Int32(0), rc_v, fx.Int32(1)):
                            r = fx.Int32(r)
                            if (found_pos < fx.Int32(0)) & (
                                st[v_l2p_base + r] == victim_pid
                            ):
                                found_pos = r

                        if found_pos >= fx.Int32(0):
                            new_rc_v = rc_v - fx.Int32(1)
                            for j in range(found_pos, new_rc_v, fx.Int32(1)):
                                j = fx.Int32(j)
                                st[v_l2p_base + j] = st[v_l2p_base + j + fx.Int32(1)]
                            st[v_l2p_base + new_rc_v] = fx.Int32(-1)
                            st[rcnt_off + victim_logical] = new_rc_v

                            v_lut_base = lut_off + victim_logical * fx.Int32(
                                ROUTE_LUT_SLOTS
                            )
                            for s in range_constexpr(ROUTE_LUT_SLOTS):
                                rep_idx = (fx.Int32(s) * new_rc_v) // fx.Int32(
                                    ROUTE_LUT_SLOTS
                                )
                                st[v_lut_base + fx.Int32(s)] = st[v_l2p_base + rep_idx]

                            n_multi = fx.Int32(0)
                            for e in range(fx.Int32(0), e_log, fx.Int32(1)):
                                e = fx.Int32(e)
                                if st[rcnt_off + e] > fx.Int32(1):
                                    st[multi_off + n_multi] = e
                                    n_multi = n_multi + fx.Int32(1)
                            st[fx.Int32(6)] = n_multi

                            sig_t = ptr_buf_tensor(arg_sig_counts, fx.Int64)
                            pair_idx = src_rank * fx.Int32(world_size) + dst_rank
                            new_sig = sig_t[pair_idx] + fx.Int64(1)
                            sig_t[pair_idx] = new_sig

                            seq = ms[fx.Int32(MIG_F_SEQ)]
                            staging_slot = seq & fx.Int32(1)
                            ms[fx.Int32(MIG_F_SEQ)] = seq + fx.Int32(1)

                            ms[fx.Int32(MIG_F_LAYER_ID)] = layer_id
                            ms[fx.Int32(MIG_F_HOT_LOGICAL)] = hot_logical
                            ms[fx.Int32(MIG_F_SRC_RANK)] = src_rank
                            ms[fx.Int32(MIG_F_SRC_SLOT)] = src_slot
                            ms[fx.Int32(MIG_F_DST_RANK)] = dst_rank
                            ms[fx.Int32(MIG_F_VICTIM_SLOT)] = victim_slot
                            ms[fx.Int32(MIG_F_COMMIT_STEP)] = commit_step
                            ms[fx.Int32(MIG_F_SIG_EXPECTED)] = fx.Int32(
                                new_sig & fx.Int64(0xFFFFFFFF)
                            )
                            ms[fx.Int32(MIG_F_STAGING_SLOT)] = staging_slot
                            ms[fx.Int32(MIG_F_VICTIM_LOGICAL)] = victim_logical
                            ms[fx.Int32(MIG_F_COPY_ACTIVE)] = fx.Int32(0)
                            ms[fx.Int32(MIG_F_WG_DONE)] = fx.Int32(0)
                            ms[fx.Int32(MIG_F_STATE)] = fx.Int32(MIG_QUIESCED)

    @flyc.jit
    def launch(
        arg_route_state: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_sig_counts: fx.Int64,
        layer_id: fx.Int32,
        hot_logical: fx.Int32,
        victim_logical: fx.Int32,
        src_rank: fx.Int32,
        src_slot: fx.Int32,
        dst_rank: fx.Int32,
        victim_slot: fx.Int32,
        commit_step: fx.Int32,
        stream: fx.Stream,
    ):
        _quiesce(
            arg_route_state,
            arg_mig_state,
            arg_sig_counts,
            layer_id,
            hot_logical,
            victim_logical,
            src_rank,
            src_slot,
            dst_rank,
            victim_slot,
            commit_step,
        ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


@functools.cache
def _build_elect_and_quiesce_kernel(world_size: int, epr: int, block_size: int = 256):
    """1-WG parallel kernel: 4-gate sustained-skew election + deterministic victim quiesce.

    All threads in the workgroup cooperatively scan logical experts ``0..e_log-1`` with exact
    int64 rank-load sums and deterministic tie-breaking (identical to a serial ascending scan
    over ``e = 0..e_log-1``), ensuring 100% bit-exact consensus across all ranks with zero
    cross-rank communication.

    Gates (all evaluated on identical global ``route_state`` with zero communication):
      1. Sustained rank-level skew: ``max_rank_load / mean_rank_load >= skew_num / skew_den``
         for ``min_skew_streak`` consecutive calls (resets streak to 0 on any balanced step).
      2. Volume & cooldown guard: ``total_ema >= min_total_ema`` (skips tiny Decode noise)
         and ``step_cnt >= cooldown_until``.
      3. Bottleneck expert on ``hottest_rank``: ``hot_e`` must host a replica on ``hottest_rank``.
      4. Cold-rank destination + post-swap anti-ping-pong hysteresis: ``victim`` must have
         ``rc >= 2``, sit on a cold rank (``rank_load[dst] <= mean_rank_load``) not already
         hosting ``hot_e``, and satisfy
         ``(hot_ema / (hot_rc + 1)) * min_ratio_den >= (vic_ema / (vic_rc - 1)) * min_ratio_num``.
    """
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import const_expr, range_constexpr, rocdl
    from flydsl.expr.typing import T
    from ._vendor.tensor_shim import ptr_buf_tensor
    from ._vendor.waveops import _wave_inclusive_scan_i32

    ws = int(world_size)
    wg_size = int(block_size)
    if wg_size not in (64, 128, 256):
        raise ValueError(f"block_size must be 64, 128, or 256, got {block_size}")
    if ws > 16 and wg_size > 128:
        wg_size = 128
    num_waves = wg_size // 64

    lanes_per_rank = 64
    while lanes_per_rank > 1 and (ws * lanes_per_rank > wg_size):
        lanes_per_rank //= 2
    cols_per_lane = wg_size // lanes_per_rank
    red_dists = tuple(1 << b for b in range(lanes_per_rank.bit_length() - 2, -1, -1))

    # LDS layout (raw Int32 byte offsets from SharedAllocator struct base):
    #   [0 .. rloads_bytes):                 per-thread int64 rloads[ws, wg_size] (zero bank conflict)
    #   [final_rloads_off .. +ws*8):         reduced int64 rloads[ws]
    #   [hot_red_off .. +num_waves*16):      cross-wave Pass 2 (hot_e, em, rc, pid)
    #   [vic_red_off .. +num_waves*20):      cross-wave Pass 3 (vic_e, em, rc, pid, pos)
    #   [multi_cnt_off .. +num_waves*4):     cross-wave multi-replica compaction counts
    rloads_bytes = ws * wg_size * 8
    final_rloads_off = rloads_bytes
    hot_red_off = final_rloads_off + ws * 8
    vic_red_off = hot_red_off + num_waves * 16
    multi_cnt_off = vic_red_off + num_waves * 20
    total_lds_bytes = ((multi_cnt_off + num_waves * 4 + 15) // 16) * 16

    @fx.struct
    class ElectLds:
        buf: fx.Array[fx.Int8, total_lds_bytes, 16]

    def _lds_load_i64(byte_addr_i32):
        ptr = fx.inttoptr(
            fx.PointerType.get(T.i64, fx.AddressSpace.Shared, 8),
            fx.Int32(byte_addr_i32),
        )
        return fx.Int64(fx.ptr_load(ptr))

    def _lds_store_i64(byte_addr_i32, val_i64):
        ptr = fx.inttoptr(
            fx.PointerType.get(T.i64, fx.AddressSpace.Shared, 8),
            fx.Int32(byte_addr_i32),
        )
        fx.ptr_store(fx.Int64(val_i64), ptr)

    def _lds_load_i32(byte_addr_i32):
        ptr = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4),
            fx.Int32(byte_addr_i32),
        )
        return fx.Int32(fx.ptr_load(ptr))

    def _lds_store_i32(byte_addr_i32, val_i32):
        ptr = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4),
            fx.Int32(byte_addr_i32),
        )
        fx.ptr_store(fx.Int32(val_i32), ptr)

    def _bperm_i32(val_i32, src_lane_i32):
        return fx.Int32(rocdl.ds_bpermute(T.i32, src_lane_i32 * fx.Int32(4), val_i32))

    def _bperm_i64(val_i64, src_lane_i32):
        lo = fx.Int32(val_i64 & fx.Int64(0xFFFFFFFF))
        hi = fx.Int32((val_i64 >> fx.Int64(32)) & fx.Int64(0xFFFFFFFF))
        p_lo = _bperm_i32(lo, src_lane_i32)
        p_hi = _bperm_i32(hi, src_lane_i32)
        return (fx.Int64(p_hi) << fx.Int64(32)) | (
            fx.Int64(p_lo) & fx.Int64(0xFFFFFFFF)
        )

    @flyc.kernel(
        name=f"async_eplb_elect_quiesce_w{ws}_e{int(epr)}_b{wg_size}_v7",
        known_block_size=[wg_size, 1, 1],
    )
    def _elect_quiesce(
        arg_route_state: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_sig_counts: fx.Int64,
        arg_layer_gate: fx.Int64,
        arg_telemetry: fx.Int64,
        arg_rank_loads: fx.Int64,
        arg_decode_primary: fx.Int64,
        layer_id: fx.Int32,
        min_ratio_num: fx.Int32,
        min_ratio_den: fx.Int32,
        commit_delay: fx.Int32,
        skew_num: fx.Int32,
        skew_den: fx.Int32,
        min_skew_streak: fx.Int32,
        min_total_ema: fx.Int32,
        cooldown_steps: fx.Int32,
        elect_interval: fx.Int32,
    ):
        _ = arg_rank_loads
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid & fx.Int32(63)
        wave_id = tid >> fx.Int32(6)
        lds = fx.SharedAllocator().allocate(ElectLds).peek()
        lds_base = fx.Int32(fx.ptrtoint(lds.buf.ptr))

        t0 = fx.Int64(0)
        if tid == fx.Int32(0):
            t0 = memrealtime()

        tel = ptr_buf_tensor(arg_telemetry, fx.Int64)
        ms = ptr_buf_tensor(arg_mig_state, fx.Int32)
        lg = ptr_buf_tensor(arg_layer_gate, fx.Int32)
        st = ptr_buf_tensor(arg_route_state, fx.Int32)
        lg_base = layer_id * fx.Int32(2)
        state = ms[fx.Int32(MIG_F_STATE)]
        step_cnt = st[fx.Int32(7)]
        update_mask = st[fx.Int32(9)]

        interval_ok = fx.Int32(1)
        if elect_interval > fx.Int32(1):
            q_iv = step_cnt // elect_interval
            if step_cnt != q_iv * elect_interval:
                interval_ok = fx.Int32(0)

        if (
            (state == fx.Int32(MIG_IDLE))
            & ((step_cnt & update_mask) == fx.Int32(0))
            & (interval_ok != fx.Int32(0))
        ):
            cooldown_until = lg[lg_base + fx.Int32(1)]
            in_cooldown = step_cnt < cooldown_until
            if in_cooldown & (min_skew_streak >= fx.Int32(1)):
                if tid == fx.Int32(0):
                    lg[lg_base] = fx.Int32(0)
                    ms[fx.Int32(MIG_F_SKEW_STREAK)] = fx.Int32(0)
            else:
                e_log = st[fx.Int32(0)]
                max_rep = st[fx.Int32(1)]
                lut_off = st[fx.Int32(2)]
                l2p_off = st[fx.Int32(3)]
                rcnt_off = st[fx.Int32(4)]
                ema_off = st[fx.Int32(5)]
                multi_off = ema_off + e_log

                is_decode = st[fx.Int32(8)] == fx.Int32(LPLB_ALGO_DECODE)
                eff_sbm_q4 = st[fx.Int32(12)]

                # Pass 1 (parallel): accumulate per-rank int64 loads into conflict-free LDS [ws, wg_size].
                # In Decode mode, follow LPLB_ALGO_DECODE: assign affine HBM+compute cost (sbm_q4 + ema)
                # 100% to each expert's active primary replica lut[e, 0], while tracking raw EMA separately
                # so min_total_ema strictly filters low-token idle steps.
                for r in range_constexpr(ws):
                    _lds_store_i64(
                        lds_base + (fx.Int32(r * wg_size) + tid) * fx.Int32(8),
                        fx.Int64(0),
                    )

                my_raw_ema = fx.Int64(0)
                for e in range(tid, e_log, fx.Int32(wg_size)):
                    e = fx.Int32(e)
                    rc = st[rcnt_off + e]
                    em = st[ema_off + e]
                    if (rc >= fx.Int32(1)) & (em > fx.Int32(0)):
                        my_raw_ema = my_raw_ema + fx.Int64(em)
                        if is_decode:
                            p_prim = st[lut_off + e * fx.Int32(ROUTE_LUT_SLOTS)]
                            if p_prim >= fx.Int32(0):
                                pr = p_prim // fx.Int32(epr)
                                addr = lds_base + (
                                    pr * fx.Int32(wg_size) + tid
                                ) * fx.Int32(8)
                                _lds_store_i64(
                                    addr,
                                    _lds_load_i64(addr)
                                    + fx.Int64(eff_sbm_q4)
                                    + fx.Int64(em),
                                )
                        elif rc == fx.Int32(1):
                            p = st[l2p_off + e * max_rep]
                            if p >= fx.Int32(0):
                                pr = p // fx.Int32(epr)
                                addr = lds_base + (
                                    pr * fx.Int32(wg_size) + tid
                                ) * fx.Int32(8)
                                _lds_store_i64(addr, _lds_load_i64(addr) + fx.Int64(em))
                        else:
                            share = fx.Int64(0)
                            if rc == fx.Int32(2):
                                share = fx.Int64(em >> fx.Int32(1))
                            else:
                                share = fx.Int64(em // rc)
                            e_l2p = l2p_off + e * max_rep
                            for j in range(fx.Int32(0), rc, fx.Int32(1)):
                                j = fx.Int32(j)
                                p = st[e_l2p + j]
                                if p >= fx.Int32(0):
                                    pr = p // fx.Int32(epr)
                                    addr = lds_base + (
                                        pr * fx.Int32(wg_size) + tid
                                    ) * fx.Int32(8)
                                    _lds_store_i64(addr, _lds_load_i64(addr) + share)

                # Parallel exact int64 reduction across all threads for all ranks + raw EMA.
                fx.barrier()
                for dist in (32, 16, 8, 4, 2, 1):
                    my_raw_ema = my_raw_ema + _bperm_i64(
                        my_raw_ema, lane ^ fx.Int32(dist)
                    )
                if lane == fx.Int32(0):
                    _lds_store_i64(
                        lds_base + fx.Int32(hot_red_off) + wave_id * fx.Int32(8),
                        my_raw_ema,
                    )
                r_red = tid // fx.Int32(lanes_per_rank)
                c_red = tid & fx.Int32(lanes_per_rank - 1)
                acc = fx.Int64(0)
                if r_red < fx.Int32(ws):
                    row_base = lds_base + r_red * fx.Int32(wg_size * 8)
                    for k in range_constexpr(cols_per_lane):
                        col = c_red + fx.Int32(k * lanes_per_rank)
                        acc = acc + _lds_load_i64(row_base + col * fx.Int32(8))
                for dist in red_dists:
                    acc = acc + _bperm_i64(acc, lane ^ fx.Int32(dist))
                if (r_red < fx.Int32(ws)) & (c_red == fx.Int32(0)):
                    _lds_store_i64(
                        lds_base + fx.Int32(final_rloads_off) + r_red * fx.Int32(8),
                        acc,
                    )
                fx.barrier()

                total_raw_ema = fx.Int64(0)
                for w in range_constexpr(num_waves):
                    total_raw_ema = total_raw_ema + _lds_load_i64(
                        lds_base + fx.Int32(hot_red_off + w * 8)
                    )
                # Gate 1 & 2: hottest_rank (smallest r on tie), min_rload, total_ema (cost), volume, cooldown, skew ratio.
                r0 = _lds_load_i64(lds_base + fx.Int32(final_rloads_off))
                hottest_rank = fx.Int32(0)
                max_rload = r0
                min_rload = r0
                total_ema = r0
                for r in range_constexpr(1, ws):
                    rl = _lds_load_i64(lds_base + fx.Int32(final_rloads_off + r * 8))
                    total_ema = total_ema + rl
                    better_r = rl > max_rload
                    max_rload = better_r.select(rl, max_rload)
                    hottest_rank = better_r.select(fx.Int32(r), hottest_rank)
                    min_rload = (rl < min_rload).select(rl, min_rload)

                vol_ok = total_raw_ema >= fx.Int64(min_total_ema)
                cd_ok = step_cnt >= cooldown_until
                skew_ok = (total_ema > fx.Int64(0)) & (
                    max_rload * fx.Int64(skew_den) * fx.Int64(ws)
                    >= total_ema * fx.Int64(skew_num)
                )
                if tid == fx.Int32(0):
                    cur_streak = lg[lg_base]
                    upd_streak = (vol_ok & cd_ok & skew_ok).select(
                        cur_streak + fx.Int32(1), fx.Int32(0)
                    )
                    lg[lg_base] = upd_streak
                    ms[fx.Int32(MIG_F_SKEW_STREAK)] = upd_streak
                    _lds_store_i32(lds_base + fx.Int32(hot_red_off), upd_streak)
                fx.barrier()
                new_streak = _lds_load_i32(lds_base + fx.Int32(hot_red_off))

                if new_streak >= min_skew_streak:
                    # Pass 2 (parallel): hottest logical expert on hottest_rank (tie -> smaller e).
                    hot_e = fx.Int32(-1)
                    hot_em = fx.Int32(0)
                    hot_rc_i32 = fx.Int32(1)
                    src_pid_best = fx.Int32(-1)
                    for e in range(tid, e_log, fx.Int32(wg_size)):
                        e = fx.Int32(e)
                        rc = st[rcnt_off + e]
                        em = st[ema_off + e]
                        eligible = (
                            (rc >= fx.Int32(1))
                            & (rc < max_rep)
                            & (rc < fx.Int32(ws))
                            & (em > fx.Int32(0))
                        )
                        if eligible:
                            e_l2p = l2p_off + e * max_rep
                            on_hot_pid = fx.Int32(-1)
                            if is_decode:
                                p_prim = st[lut_off + e * fx.Int32(ROUTE_LUT_SLOTS)]
                                if (
                                    (p_prim >= fx.Int32(0))
                                    & ((p_prim // fx.Int32(epr)) == hottest_rank)
                                    & (
                                        fx.Int64(eff_sbm_q4) + fx.Int64(em)
                                        < (max_rload - min_rload)
                                    )
                                ):
                                    on_hot_pid = p_prim
                            else:
                                for j in range(fx.Int32(0), rc, fx.Int32(1)):
                                    j = fx.Int32(j)
                                    p = st[e_l2p + j]
                                    if (p >= fx.Int32(0)) & (
                                        (p // fx.Int32(epr)) == hottest_rank
                                    ):
                                        if on_hot_pid < fx.Int32(0):
                                            on_hot_pid = p
                            if on_hot_pid >= fx.Int32(0):
                                rc_cmp = is_decode.select(fx.Int32(1), rc)
                                hrc_cmp = is_decode.select(fx.Int32(1), hot_rc_i32)
                                better_h = (hot_e < fx.Int32(0)) | (
                                    fx.Int64(em) * fx.Int64(hrc_cmp)
                                    > fx.Int64(hot_em) * fx.Int64(rc_cmp)
                                )
                                hot_e = better_h.select(e, hot_e)
                                hot_em = better_h.select(em, hot_em)
                                hot_rc_i32 = better_h.select(rc, hot_rc_i32)
                                src_pid_best = better_h.select(on_hot_pid, src_pid_best)

                    for dist in (32, 16, 8, 4, 2, 1):
                        h_pl = lane ^ fx.Int32(dist)
                        h_pe = _bperm_i32(hot_e, h_pl)
                        h_pem = _bperm_i32(hot_em, h_pl)
                        h_prc = _bperm_i32(hot_rc_i32, h_pl)
                        h_ppid = _bperm_i32(src_pid_best, h_pl)
                        h_lhs = fx.Int64(h_pem) * fx.Int64(
                            is_decode.select(fx.Int32(1), hot_rc_i32)
                        )
                        h_rhs = fx.Int64(hot_em) * fx.Int64(
                            is_decode.select(fx.Int32(1), h_prc)
                        )
                        h_take = (h_pe >= fx.Int32(0)) & (
                            (hot_e < fx.Int32(0))
                            | (h_lhs > h_rhs)
                            | ((h_lhs == h_rhs) & (h_pe < hot_e))
                        )
                        hot_e = h_take.select(h_pe, hot_e)
                        hot_em = h_take.select(h_pem, hot_em)
                        hot_rc_i32 = h_take.select(h_prc, hot_rc_i32)
                        src_pid_best = h_take.select(h_ppid, src_pid_best)

                    if const_expr(num_waves > 1):
                        if lane == fx.Int32(0):
                            h_wo = (
                                lds_base
                                + fx.Int32(hot_red_off)
                                + wave_id * fx.Int32(16)
                            )
                            _lds_store_i32(h_wo, hot_e)
                            _lds_store_i32(h_wo + fx.Int32(4), hot_em)
                            _lds_store_i32(h_wo + fx.Int32(8), hot_rc_i32)
                            _lds_store_i32(h_wo + fx.Int32(12), src_pid_best)
                        fx.barrier()
                        h_w0 = lds_base + fx.Int32(hot_red_off)
                        hot_e = _lds_load_i32(h_w0)
                        hot_em = _lds_load_i32(h_w0 + fx.Int32(4))
                        hot_rc_i32 = _lds_load_i32(h_w0 + fx.Int32(8))
                        src_pid_best = _lds_load_i32(h_w0 + fx.Int32(12))
                        for w in range_constexpr(1, num_waves):
                            h_ww = lds_base + fx.Int32(hot_red_off + w * 16)
                            h_we = _lds_load_i32(h_ww)
                            h_wem = _lds_load_i32(h_ww + fx.Int32(4))
                            h_wrc = _lds_load_i32(h_ww + fx.Int32(8))
                            h_wpid = _lds_load_i32(h_ww + fx.Int32(12))
                            h_wlhs = fx.Int64(h_wem) * fx.Int64(
                                is_decode.select(fx.Int32(1), hot_rc_i32)
                            )
                            h_wrhs = fx.Int64(hot_em) * fx.Int64(
                                is_decode.select(fx.Int32(1), h_wrc)
                            )
                            h_wtake = (h_we >= fx.Int32(0)) & (
                                (hot_e < fx.Int32(0))
                                | (h_wlhs > h_wrhs)
                                | ((h_wlhs == h_wrhs) & (h_we < hot_e))
                            )
                            hot_e = h_wtake.select(h_we, hot_e)
                            hot_em = h_wtake.select(h_wem, hot_em)
                            hot_rc_i32 = h_wtake.select(h_wrc, hot_rc_i32)
                            src_pid_best = h_wtake.select(h_wpid, src_pid_best)

                    if hot_e >= fx.Int32(0):
                        h_l2p_base = l2p_off + hot_e * max_rep
                        hot_rank_mask = fx.Int32(0)
                        for r in range(fx.Int32(0), hot_rc_i32, fx.Int32(1)):
                            r = fx.Int32(r)
                            p = st[h_l2p_base + r]
                            if p >= fx.Int32(0):
                                pr = p // fx.Int32(epr)
                                hot_rank_mask = hot_rank_mask | (fx.Int32(1) << pr)

                        cold_rank_mask = fx.Int32(0)
                        for r in range_constexpr(ws):
                            rl = _lds_load_i64(
                                lds_base + fx.Int32(final_rloads_off + r * 8)
                            )
                            if rl * fx.Int64(ws) <= total_ema:
                                cold_rank_mask = cold_rank_mask | (
                                    fx.Int32(1) << fx.Int32(r)
                                )
                        eligible_dst_mask = cold_rank_mask & (
                            fx.Int32(-1) ^ hot_rank_mask
                        )

                        # Pass 3 (parallel): coldest victim (rc >= 2) on cold non-hot rank (tie -> smaller e).
                        vic_e = fx.Int32(-1)
                        vic_em = fx.Int32(0)
                        vic_rc_i32 = fx.Int32(1)
                        vic_pid = fx.Int32(-1)
                        vic_pos = fx.Int32(-1)
                        if eligible_dst_mask != fx.Int32(0):
                            for e in range(tid, e_log, fx.Int32(wg_size)):
                                e = fx.Int32(e)
                                rc = st[rcnt_off + e]
                                if (e != hot_e) & (rc >= fx.Int32(2)):
                                    e_l2p_base = l2p_off + e * max_rep
                                    e_prim = st[lut_off + e * fx.Int32(ROUTE_LUT_SLOTS)]
                                    cand_pid = fx.Int32(-1)
                                    cand_pos = fx.Int32(-1)
                                    cand_inact = fx.Int32(0)
                                    for r in range(fx.Int32(0), rc, fx.Int32(1)):
                                        r = fx.Int32(r)
                                        p = st[e_l2p_base + r]
                                        if p >= fx.Int32(0):
                                            cr = p // fx.Int32(epr)
                                            if (
                                                (eligible_dst_mask >> cr) & fx.Int32(1)
                                            ) != fx.Int32(0):
                                                p_inact = (
                                                    is_decode & (p != e_prim)
                                                ).select(fx.Int32(1), fx.Int32(0))
                                                if (
                                                    (cand_pid < fx.Int32(0))
                                                    | (p_inact > cand_inact)
                                                    | (
                                                        (p_inact == cand_inact)
                                                        & (p < cand_pid)
                                                    )
                                                ):
                                                    cand_pid = p
                                                    cand_pos = r
                                                    cand_inact = p_inact
                                    if cand_pid >= fx.Int32(0):
                                        em = (cand_inact != fx.Int32(0)).select(
                                            fx.Int32(0), st[ema_off + e]
                                        )
                                        colder = (vic_e < fx.Int32(0)) | (
                                            fx.Int64(em) * fx.Int64(vic_rc_i32)
                                            < fx.Int64(vic_em) * fx.Int64(rc)
                                        )
                                        vic_e = colder.select(e, vic_e)
                                        vic_em = colder.select(em, vic_em)
                                        vic_rc_i32 = colder.select(rc, vic_rc_i32)
                                        vic_pid = colder.select(cand_pid, vic_pid)
                                        vic_pos = colder.select(cand_pos, vic_pos)

                            for dist in (32, 16, 8, 4, 2, 1):
                                v_pl = lane ^ fx.Int32(dist)
                                v_pe = _bperm_i32(vic_e, v_pl)
                                v_pem = _bperm_i32(vic_em, v_pl)
                                v_prc = _bperm_i32(vic_rc_i32, v_pl)
                                v_ppid = _bperm_i32(vic_pid, v_pl)
                                v_ppos = _bperm_i32(vic_pos, v_pl)
                                v_lhs = fx.Int64(v_pem) * fx.Int64(vic_rc_i32)
                                v_rhs = fx.Int64(vic_em) * fx.Int64(v_prc)
                                v_take = (v_pe >= fx.Int32(0)) & (
                                    (vic_e < fx.Int32(0))
                                    | (v_lhs < v_rhs)
                                    | ((v_lhs == v_rhs) & (v_pe < vic_e))
                                )
                                vic_e = v_take.select(v_pe, vic_e)
                                vic_em = v_take.select(v_pem, vic_em)
                                vic_rc_i32 = v_take.select(v_prc, vic_rc_i32)
                                vic_pid = v_take.select(v_ppid, vic_pid)
                                vic_pos = v_take.select(v_ppos, vic_pos)

                            if const_expr(num_waves > 1):
                                if lane == fx.Int32(0):
                                    v_wo = (
                                        lds_base
                                        + fx.Int32(vic_red_off)
                                        + wave_id * fx.Int32(20)
                                    )
                                    _lds_store_i32(v_wo, vic_e)
                                    _lds_store_i32(v_wo + fx.Int32(4), vic_em)
                                    _lds_store_i32(v_wo + fx.Int32(8), vic_rc_i32)
                                    _lds_store_i32(v_wo + fx.Int32(12), vic_pid)
                                    _lds_store_i32(v_wo + fx.Int32(16), vic_pos)
                                fx.barrier()
                                v_w0 = lds_base + fx.Int32(vic_red_off)
                                vic_e = _lds_load_i32(v_w0)
                                vic_em = _lds_load_i32(v_w0 + fx.Int32(4))
                                vic_rc_i32 = _lds_load_i32(v_w0 + fx.Int32(8))
                                vic_pid = _lds_load_i32(v_w0 + fx.Int32(12))
                                vic_pos = _lds_load_i32(v_w0 + fx.Int32(16))
                                for w in range_constexpr(1, num_waves):
                                    v_ww = lds_base + fx.Int32(vic_red_off + w * 20)
                                    v_we = _lds_load_i32(v_ww)
                                    v_wem = _lds_load_i32(v_ww + fx.Int32(4))
                                    v_wrc = _lds_load_i32(v_ww + fx.Int32(8))
                                    v_wpid = _lds_load_i32(v_ww + fx.Int32(12))
                                    v_wpos = _lds_load_i32(v_ww + fx.Int32(16))
                                    v_wlhs = fx.Int64(v_wem) * fx.Int64(vic_rc_i32)
                                    v_wrhs = fx.Int64(vic_em) * fx.Int64(v_wrc)
                                    v_wtake = (v_we >= fx.Int32(0)) & (
                                        (vic_e < fx.Int32(0))
                                        | (v_wlhs < v_wrhs)
                                        | ((v_wlhs == v_wrhs) & (v_we < vic_e))
                                    )
                                    vic_e = v_wtake.select(v_we, vic_e)
                                    vic_em = v_wtake.select(v_wem, vic_em)
                                    vic_rc_i32 = v_wtake.select(v_wrc, vic_rc_i32)
                                    vic_pid = v_wtake.select(v_wpid, vic_pid)
                                    vic_pos = v_wtake.select(v_wpos, vic_pos)

                        # Gate 3b (post-swap anti-ping-pong hysteresis):
                        hot_ema64 = fx.Int64(hot_em)
                        hot_rc64 = fx.Int64(hot_rc_i32)
                        vic_ema64 = fx.Int64(vic_em)
                        vic_rc64 = fx.Int64(vic_rc_i32)
                        pred_ok = fx.Int32(0)
                        hyst_ok = fx.Int32(0)
                        if vic_e >= fx.Int32(0):
                            dst_r_p = vic_pid // fx.Int32(epr)
                            dst_rl_p = _lds_load_i64(
                                lds_base
                                + fx.Int32(final_rloads_off)
                                + dst_r_p * fx.Int32(8)
                            )
                            ok_flag = fx.Int32(1)
                            v_l2p_chk = l2p_off + vic_e * max_rep
                            if is_decode:
                                hot_cost_d = fx.Int64(eff_sbm_q4) + hot_ema64
                                vic_cost_d = (vic_ema64 > fx.Int64(0)).select(
                                    fx.Int64(eff_sbm_q4) + vic_ema64, fx.Int64(0)
                                )
                                vic_prim_d = st[
                                    lut_off + vic_e * fx.Int32(ROUTE_LUT_SLOTS)
                                ]
                                vic_is_prim_d = vic_pid == vic_prim_d
                                pred_dst_d = (
                                    dst_rl_p
                                    - vic_is_prim_d.select(vic_cost_d, fx.Int64(0))
                                    + hot_cost_d
                                )
                                if pred_dst_d >= max_rload:
                                    ok_flag = fx.Int32(0)
                                if vic_is_prim_d & (vic_cost_d > fx.Int64(0)):
                                    fb_checked = fx.Int32(0)
                                    for j in range(
                                        fx.Int32(0), vic_rc_i32, fx.Int32(1)
                                    ):
                                        j = fx.Int32(j)
                                        if (j != vic_pos) & (fb_checked == fx.Int32(0)):
                                            p_rem = st[v_l2p_chk + j]
                                            if p_rem >= fx.Int32(0):
                                                fb_checked = fx.Int32(1)
                                                r_rem = p_rem // fx.Int32(epr)
                                                rl_rem = _lds_load_i64(
                                                    lds_base
                                                    + fx.Int32(final_rloads_off)
                                                    + r_rem * fx.Int32(8)
                                                )
                                                rem_after = (
                                                    rl_rem
                                                    + vic_cost_d
                                                    - (
                                                        (r_rem == hottest_rank).select(
                                                            hot_cost_d, fx.Int64(0)
                                                        )
                                                    )
                                                )
                                                if rem_after >= max_rload:
                                                    ok_flag = fx.Int32(0)
                                vic_disp_d = vic_is_prim_d.select(
                                    vic_cost_d, fx.Int64(0)
                                )
                                if hot_cost_d * fx.Int64(
                                    min_ratio_den
                                ) >= vic_disp_d * fx.Int64(min_ratio_num):
                                    hyst_ok = fx.Int32(1)
                            else:
                                hot_old_s = hot_ema64 // hot_rc64
                                hot_new_s = hot_ema64 // (hot_rc64 + fx.Int64(1))
                                vic_old_s = vic_ema64 // vic_rc64
                                vic_new_s = vic_ema64 // (vic_rc64 - fx.Int64(1))
                                vic_delta = vic_new_s - vic_old_s
                                pred_dst = dst_rl_p - vic_old_s + hot_new_s
                                if pred_dst >= max_rload:
                                    ok_flag = fx.Int32(0)
                                for j in range(fx.Int32(0), vic_rc_i32, fx.Int32(1)):
                                    j = fx.Int32(j)
                                    if j != vic_pos:
                                        p_rem = st[v_l2p_chk + j]
                                        if p_rem >= fx.Int32(0):
                                            r_rem = p_rem // fx.Int32(epr)
                                            rl_rem = _lds_load_i64(
                                                lds_base
                                                + fx.Int32(final_rloads_off)
                                                + r_rem * fx.Int32(8)
                                            )
                                            if r_rem == hottest_rank:
                                                if (
                                                    rl_rem
                                                    - (hot_old_s - hot_new_s)
                                                    + vic_delta
                                                    >= max_rload
                                                ):
                                                    ok_flag = fx.Int32(0)
                                            else:
                                                if rl_rem + vic_delta >= max_rload:
                                                    ok_flag = fx.Int32(0)
                                if hot_ema64 * (vic_rc64 - fx.Int64(1)) * fx.Int64(
                                    min_ratio_den
                                ) >= vic_ema64 * (hot_rc64 + fx.Int64(1)) * fx.Int64(
                                    min_ratio_num
                                ):
                                    hyst_ok = fx.Int32(1)
                            pred_ok = ok_flag
                        ratio_ok = (
                            (vic_e >= fx.Int32(0))
                            & (pred_ok != fx.Int32(0))
                            & (hyst_ok != fx.Int32(0))
                        )
                        if ratio_ok:
                            new_rc_v = vic_rc_i32 - fx.Int32(1)

                            # Parallel sorted compaction of multi_off[0..n_multi-1] (ascending e order).
                            n_multi = fx.Int32(0)
                            base_e = fx.Int32(0)
                            while base_e < e_log:
                                e = base_e + tid
                                is_m = fx.Int32(0)
                                if e < e_log:
                                    rc_e = st[rcnt_off + e]
                                    rc_e = (e == vic_e).select(new_rc_v, rc_e)
                                    is_m = (rc_e > fx.Int32(1)).select(
                                        fx.Int32(1), fx.Int32(0)
                                    )
                                incl = _wave_inclusive_scan_i32(is_m, lane)
                                w_tot = fx.Int32(
                                    rocdl.readlane(
                                        T.i32, incl.ir_value(), fx.Int32(63).ir_value()
                                    )
                                )
                                w_off = fx.Int32(0)
                                chunk_tot = w_tot
                                if const_expr(num_waves > 1):
                                    if lane == fx.Int32(0):
                                        _lds_store_i32(
                                            lds_base
                                            + fx.Int32(multi_cnt_off)
                                            + wave_id * fx.Int32(4),
                                            w_tot,
                                        )
                                    fx.barrier()
                                    chunk_tot = fx.Int32(0)
                                    for w in range_constexpr(num_waves):
                                        wc = _lds_load_i32(
                                            lds_base + fx.Int32(multi_cnt_off + w * 4)
                                        )
                                        w_off = (fx.Int32(w) < wave_id).select(
                                            w_off + wc, w_off
                                        )
                                        chunk_tot = chunk_tot + wc
                                    fx.barrier()
                                if is_m != fx.Int32(0):
                                    st[
                                        multi_off + n_multi + w_off + incl - fx.Int32(1)
                                    ] = e
                                n_multi = n_multi + chunk_tot
                                base_e = base_e + fx.Int32(wg_size)
                            fx.barrier()

                            if tid == fx.Int32(0):
                                src_rank = src_pid_best // fx.Int32(epr)
                                src_slot = src_pid_best - src_rank * fx.Int32(epr)
                                dst_rank = vic_pid // fx.Int32(epr)
                                victim_slot = vic_pid - dst_rank * fx.Int32(epr)
                                v_l2p_base = l2p_off + vic_e * max_rep
                                for j in range(vic_pos, new_rc_v, fx.Int32(1)):
                                    j = fx.Int32(j)
                                    st[v_l2p_base + j] = st[
                                        v_l2p_base + j + fx.Int32(1)
                                    ]
                                st[v_l2p_base + new_rc_v] = fx.Int32(-1)
                                st[rcnt_off + vic_e] = new_rc_v

                                v_lut_base = lut_off + vic_e * fx.Int32(ROUTE_LUT_SLOTS)
                                for s in range_constexpr(ROUTE_LUT_SLOTS):
                                    rep_idx = (fx.Int32(s) * new_rc_v) // fx.Int32(
                                        ROUTE_LUT_SLOTS
                                    )
                                    st[v_lut_base + fx.Int32(s)] = st[
                                        v_l2p_base + rep_idx
                                    ]

                                if arg_decode_primary != fx.Int64(0):
                                    dp = ptr_buf_tensor(arg_decode_primary, fx.Int32)
                                    if dp[vic_e] == vic_pid:
                                        dp[vic_e] = st[v_l2p_base]

                                st[fx.Int32(6)] = n_multi

                                sig_t = ptr_buf_tensor(arg_sig_counts, fx.Int64)
                                pair_idx = src_rank * fx.Int32(ws) + dst_rank
                                new_sig = sig_t[pair_idx] + fx.Int64(1)
                                sig_t[pair_idx] = new_sig

                                seq = ms[fx.Int32(MIG_F_SEQ)]
                                staging_slot = seq & fx.Int32(1)
                                ms[fx.Int32(MIG_F_SEQ)] = seq + fx.Int32(1)

                                ms[fx.Int32(MIG_F_LAYER_ID)] = layer_id
                                ms[fx.Int32(MIG_F_HOT_LOGICAL)] = hot_e
                                ms[fx.Int32(MIG_F_SRC_RANK)] = src_rank
                                ms[fx.Int32(MIG_F_SRC_SLOT)] = src_slot
                                ms[fx.Int32(MIG_F_DST_RANK)] = dst_rank
                                ms[fx.Int32(MIG_F_VICTIM_SLOT)] = victim_slot
                                ms[fx.Int32(MIG_F_COMMIT_STEP)] = (
                                    step_cnt + commit_delay
                                )
                                ms[fx.Int32(MIG_F_SIG_EXPECTED)] = fx.Int32(
                                    new_sig & fx.Int64(0xFFFFFFFF)
                                )
                                ms[fx.Int32(MIG_F_STAGING_SLOT)] = staging_slot
                                ms[fx.Int32(MIG_F_VICTIM_LOGICAL)] = vic_e
                                ms[fx.Int32(MIG_F_COPY_ACTIVE)] = fx.Int32(0)
                                ms[fx.Int32(MIG_F_WG_DONE)] = fx.Int32(0)
                                lg[lg_base] = fx.Int32(0)
                                lg[lg_base + fx.Int32(1)] = step_cnt + cooldown_steps
                                ms[fx.Int32(MIG_F_SKEW_STREAK)] = fx.Int32(0)
                                ms[fx.Int32(MIG_F_COOLDOWN_UNTIL)] = (
                                    step_cnt + cooldown_steps
                                )
                                ms[fx.Int32(MIG_F_STATE)] = fx.Int32(MIG_QUIESCED)
                                tel[fx.Int32(TEL_ELECTIONS_OK)] = tel[
                                    fx.Int32(TEL_ELECTIONS_OK)
                                ] + fx.Int64(1)

        if tid == fx.Int32(0):
            t1 = memrealtime()
            tel[fx.Int32(TEL_ELECT_CALLS)] = tel[fx.Int32(TEL_ELECT_CALLS)] + fx.Int64(
                1
            )
            tel[fx.Int32(TEL_ELECT_TICKS)] = tel[fx.Int32(TEL_ELECT_TICKS)] + (t1 - t0)

    @flyc.jit
    def launch(
        arg_route_state: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_sig_counts: fx.Int64,
        arg_layer_gate: fx.Int64,
        arg_telemetry: fx.Int64,
        arg_rank_loads: fx.Int64,
        arg_decode_primary: fx.Int64,
        layer_id: fx.Int32,
        min_ratio_num: fx.Int32,
        min_ratio_den: fx.Int32,
        commit_delay: fx.Int32,
        skew_num: fx.Int32,
        skew_den: fx.Int32,
        min_skew_streak: fx.Int32,
        min_total_ema: fx.Int32,
        cooldown_steps: fx.Int32,
        elect_interval: fx.Int32,
        stream: fx.Stream,
    ):
        _elect_quiesce(
            arg_route_state,
            arg_mig_state,
            arg_sig_counts,
            arg_layer_gate,
            arg_telemetry,
            arg_rank_loads,
            arg_decode_primary,
            layer_id,
            min_ratio_num,
            min_ratio_den,
            commit_delay,
            skew_num,
            skew_den,
            min_skew_streak,
            min_total_ema,
            cooldown_steps,
            elect_interval,
        ).launch(grid=(1, 1, 1), block=(wg_size, 1, 1), stream=stream)

    return launch


@functools.cache
def _build_submit_async_kernel(
    rank: int,
    queue_id: int,
    slot_bytes: int,
    region_offs: tuple[int, int, int, int],
    region_sizes: tuple[int, int, int, int],
):
    """1-WG non-blocking kernel: post 4 SDMA put_ptr ops + trailing signal, ring doorbell, exit."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import const_expr, range_constexpr
    import mori.cco.device.flydsl as cco

    @flyc.kernel(
        name=f"eplb_mig_submit_r{rank}_q{queue_id}_v2",
        known_block_size=[64, 1, 1],
    )
    def _submit(
        dev_comm: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_p2p_staging: fx.Int64,
        arg_layer_ptrs: fx.Int64,
        arg_layer_strides: fx.Int64,
        arg_telemetry: fx.Int64,
        expected_layer_id: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        if tid == fx.Int32(0):
            t0 = memrealtime()
            tel = ptr_buf_tensor(arg_telemetry, fx.Int64)
            ms = ptr_buf_tensor(arg_mig_state, fx.Int32)
            state = ms[fx.Int32(MIG_F_STATE)]
            cur_layer = ms[fx.Int32(MIG_F_LAYER_ID)]
            layer_match = (expected_layer_id < fx.Int32(0)) | (
                cur_layer == expected_layer_id
            )
            did_active = fx.Int32(0)
            if (state == fx.Int32(MIG_QUIESCED)) & layer_match:
                did_active = fx.Int32(1)
                src_rank = ms[fx.Int32(MIG_F_SRC_RANK)]
                src_slot = ms[fx.Int32(MIG_F_SRC_SLOT)]
                dst_rank = ms[fx.Int32(MIG_F_DST_RANK)]
                staging_slot = ms[fx.Int32(MIG_F_STAGING_SLOT)]

                if src_rank == fx.Int32(rank):
                    lptrs = ptr_buf_tensor(arg_layer_ptrs, fx.Int64)
                    lstrides = ptr_buf_tensor(arg_layer_strides, fx.Int64)
                    base_idx = cur_layer * fx.Int32(4)
                    if lptrs[base_idx] != fx.Int64(0):
                        comm_ops.fence_system_release()
                        p2p = ptr_buf_tensor(arg_p2p_staging, fx.Int64)
                        dst_slot_base = p2p[dst_rank] + fx.Int64(
                            staging_slot
                        ) * fx.Int64(slot_bytes)
                        sdma = cco.DevComm(dev_comm).sdma()

                        # Aggregate all 4 regions + trailing (local+remote) signal into one doorbell.
                        for k in range_constexpr(4):
                            src_va = (
                                lptrs[base_idx + fx.Int32(k)]
                                + fx.Int64(src_slot) * lstrides[base_idx + fx.Int32(k)]
                            )
                            dst_va = dst_slot_base + fx.Int64(region_offs[k])
                            if const_expr(k < 3):
                                sdma.put_ptr(
                                    dst_rank,
                                    dst_va,
                                    src_va,
                                    fx.Int64(region_sizes[k]),
                                    fx.Int32(queue_id),
                                    coop=cco.CoopScope.THREAD,
                                    local_signal=False,
                                    remote_signal=False,
                                    aggregate=True,
                                )
                            else:
                                sdma.put_ptr(
                                    dst_rank,
                                    dst_va,
                                    src_va,
                                    fx.Int64(region_sizes[k]),
                                    fx.Int32(queue_id),
                                    coop=cco.CoopScope.THREAD,
                                    local_signal=True,
                                    remote_signal=True,
                                    aggregate=True,
                                )

                        sdma.commit(
                            dst_rank, fx.Int32(queue_id), coop=cco.CoopScope.THREAD
                        )

                ms[fx.Int32(MIG_F_STATE)] = fx.Int32(MIG_COPYING)
            t1 = memrealtime()
            dt = t1 - t0
            tel[fx.Int32(TEL_SUBMIT_CALLS)] = tel[
                fx.Int32(TEL_SUBMIT_CALLS)
            ] + fx.Int64(1)
            tel[fx.Int32(TEL_SUBMIT_TICKS)] = tel[fx.Int32(TEL_SUBMIT_TICKS)] + dt
            if did_active != fx.Int32(0):
                tel[fx.Int32(TEL_SUBMIT_ACTIVE)] = tel[
                    fx.Int32(TEL_SUBMIT_ACTIVE)
                ] + fx.Int64(1)
                tel[fx.Int32(TEL_SUBMIT_ACTIVE_TICKS)] = (
                    tel[fx.Int32(TEL_SUBMIT_ACTIVE_TICKS)] + dt
                )

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_p2p_staging: fx.Int64,
        arg_layer_ptrs: fx.Int64,
        arg_layer_strides: fx.Int64,
        arg_telemetry: fx.Int64,
        expected_layer_id: fx.Int32,
        stream: fx.Stream,
    ):
        _submit(
            dev_comm,
            arg_mig_state,
            arg_p2p_staging,
            arg_layer_ptrs,
            arg_layer_strides,
            arg_telemetry,
            expected_layer_id,
        ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


@functools.cache
def _build_commit_async_kernels(
    rank: int,
    world_size: int,
    epr: int,
    queue_id: int,
    slot_bytes: int,
    region_offs: tuple[int, int, int, int],
    region_sizes: tuple[int, int, int, int],
    copy_wgs: int = _COPY_WGS,
):
    """Two-kernel stream sequence for async receive/finalize:

    1. ``eplb_mig_commit_wait`` (1 WG): checks ``COPYING`` & ``(force or step_cnt >= commit_step)``;
       calls ``quiet_queue`` on ``src_rank`` and ``wait_signal`` + system acquire on ``dst_rank``.
    2. ``eplb_mig_commit_copy`` (``copy_wgs`` WGs): on ``dst_rank``, performs vectorized 128-bit
       HBM3E copy from local staging buffer into ``w1/w1_scale/w2/w2_scale[victim_slot]``; on all
       ranks, the last finishing WG atomically publishes ``victim_pid`` into ``route_state`` and
       resets ``mig_state[0] = IDLE``.
    """
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import const_expr, range_constexpr, rocdl
    import mori.cco.device.flydsl as cco

    @flyc.kernel(
        name=f"eplb_mig_commit_wait_r{rank}_w{world_size}_q{queue_id}_v2",
        known_block_size=[64, 1, 1],
    )
    def _commit_wait(
        dev_comm: fx.Int64,
        arg_route_state: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_sig_counts: fx.Int64,
        arg_telemetry: fx.Int64,
        expected_layer_id: fx.Int32,
        force_flag: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        if tid == fx.Int32(0):
            t0 = memrealtime()
            tel = ptr_buf_tensor(arg_telemetry, fx.Int64)
            ms = ptr_buf_tensor(arg_mig_state, fx.Int32)
            st = ptr_buf_tensor(arg_route_state, fx.Int32)
            state = ms[fx.Int32(MIG_F_STATE)]
            cur_layer = ms[fx.Int32(MIG_F_LAYER_ID)]
            commit_step = ms[fx.Int32(MIG_F_COMMIT_STEP)]
            step_cnt = st[fx.Int32(7)]

            layer_match = (expected_layer_id < fx.Int32(0)) | (
                cur_layer == expected_layer_id
            )
            step_ok = (force_flag != fx.Int32(0)) | (step_cnt >= commit_step)
            ready = (state == fx.Int32(MIG_COPYING)) & layer_match & step_ok

            if ready:
                src_rank = ms[fx.Int32(MIG_F_SRC_RANK)]
                dst_rank = ms[fx.Int32(MIG_F_DST_RANK)]
                sdma = cco.DevComm(dev_comm).sdma()
                if src_rank == fx.Int32(rank):
                    sdma.quiet_queue(dst_rank, fx.Int32(queue_id))
                if dst_rank == fx.Int32(rank):
                    sig_t = ptr_buf_tensor(arg_sig_counts, fx.Int64)
                    sig_expected = sig_t[src_rank * fx.Int32(world_size) + dst_rank]
                    sdma.wait_signal(src_rank, fx.Int32(queue_id), sig_expected)
                    comm_ops.fence_system_acquire()
                ms[fx.Int32(MIG_F_WG_DONE)] = fx.Int32(0)
                ms[fx.Int32(MIG_F_COPY_ACTIVE)] = fx.Int32(1)
                t1 = memrealtime()
                tel[fx.Int32(TEL_COMMIT_CALLS)] = tel[
                    fx.Int32(TEL_COMMIT_CALLS)
                ] + fx.Int64(1)
                tel[fx.Int32(TEL_COMMIT_ACTIVE)] = tel[
                    fx.Int32(TEL_COMMIT_ACTIVE)
                ] + fx.Int64(1)
                tel[fx.Int32(TEL_COMMIT_WAIT_TICKS)] = tel[
                    fx.Int32(TEL_COMMIT_WAIT_TICKS)
                ] + (t1 - t0)
            else:
                ms[fx.Int32(MIG_F_COPY_ACTIVE)] = fx.Int32(0)
                t1 = memrealtime()
                tel[fx.Int32(TEL_COMMIT_CALLS)] = tel[
                    fx.Int32(TEL_COMMIT_CALLS)
                ] + fx.Int64(1)
                tel[fx.Int32(TEL_COMMIT_NOOP_TICKS)] = tel[
                    fx.Int32(TEL_COMMIT_NOOP_TICKS)
                ] + (t1 - t0)

    @flyc.kernel(
        name=f"eplb_mig_commit_copy_r{rank}_w{world_size}_e{epr}_g{copy_wgs}_v2",
        known_block_size=[_COPY_THREADS, 1, 1],
    )
    def _commit_copy_publish(
        arg_route_state: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_local_staging_base: fx.Int64,
        arg_layer_ptrs: fx.Int64,
        arg_layer_strides: fx.Int64,
        arg_telemetry: fx.Int64,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        t0 = memrealtime()
        copy_active = uniform_i32(
            comm_ops.load_i32_global_agent(
                arg_mig_state + fx.Int64(MIG_F_COPY_ACTIVE * 4)
            )
        )
        if copy_active != fx.Int32(0):
            ms = ptr_buf_tensor(arg_mig_state, fx.Int32)
            cur_layer = uniform_i32(ms[fx.Int32(MIG_F_LAYER_ID)])
            dst_rank = uniform_i32(ms[fx.Int32(MIG_F_DST_RANK)])
            victim_slot = uniform_i32(ms[fx.Int32(MIG_F_VICTIM_SLOT)])
            staging_slot = uniform_i32(ms[fx.Int32(MIG_F_STAGING_SLOT)])

            if dst_rank == fx.Int32(rank):
                if tid == fx.Int32(0):
                    comm_ops.fence_system_acquire()
                fx.barrier()

                lptrs = ptr_buf_tensor(arg_layer_ptrs, fx.Int64)
                lstrides = ptr_buf_tensor(arg_layer_strides, fx.Int64)
                src_slot_base = arg_local_staging_base + fx.Int64(
                    staging_slot
                ) * fx.Int64(slot_bytes)
                base_idx = cur_layer * fx.Int32(4)
                global_tid = bid * fx.Int32(_COPY_THREADS) + tid
                total_threads = fx.Int32(copy_wgs * _COPY_THREADS)

                for k in range_constexpr(4):
                    nbytes_k = int(region_sizes[k])
                    src_va = uniform_i64(src_slot_base + fx.Int64(region_offs[k]))
                    dst_va = uniform_i64(
                        lptrs[base_idx + fx.Int32(k)]
                        + fx.Int64(victim_slot) * lstrides[base_idx + fx.Int32(k)]
                    )
                    if const_expr((nbytes_k % 16) == 0):
                        nvec_k = nbytes_k // 16
                        s_vec = ptr_buf_tensor(src_va, fx.Int32, unit_elems=4)
                        d_vec = ptr_buf_tensor(dst_va, fx.Int32, unit_elems=4)
                        for v in range(global_tid, fx.Int32(nvec_k), total_threads):
                            v = fx.Int32(v)
                            vec = buf_copy_load(
                                s_vec,
                                v,
                                fx.Int32,
                                unit_elems=4,
                                cache_modifier=FROM_MEMORY,
                            )
                            buf_copy_store(
                                d_vec,
                                v,
                                vec,
                                fx.Int32,
                                unit_elems=4,
                                cache_modifier=0,
                            )
                    elif const_expr((nbytes_k % 4) == 0):
                        nw_k = nbytes_k // 4
                        s_w = ptr_buf_tensor(src_va, fx.Int32)
                        d_w = ptr_buf_tensor(dst_va, fx.Int32)
                        for w in range(global_tid, fx.Int32(nw_k), total_threads):
                            w = fx.Int32(w)
                            val = buf_copy_load(
                                s_w, w, fx.Int32, cache_modifier=FROM_MEMORY
                            )
                            buf_copy_store(d_w, w, val, fx.Int32, cache_modifier=0)
                    else:
                        s_b = ptr_buf_tensor(src_va, fx.Int8)
                        d_b = ptr_buf_tensor(dst_va, fx.Int8)
                        for b in range(global_tid, fx.Int32(nbytes_k), total_threads):
                            b = fx.Int32(b)
                            d_b[b] = s_b[b]

                fx.barrier()

            if tid == fx.Int32(0):
                rocdl.s_waitcnt(0)
                if dst_rank == fx.Int32(rank):
                    comm_ops.fence_agent_release()
                old = fx.Int32(
                    comm_ops.atomic_add_agent(
                        arg_mig_state + fx.Int64(MIG_F_WG_DONE * 4), fx.Int32(1)
                    )
                )
                if old == fx.Int32(copy_wgs - 1):
                    st = ptr_buf_tensor(arg_route_state, fx.Int32)
                    e_log = st[fx.Int32(0)]
                    max_rep = st[fx.Int32(1)]
                    lut_off = st[fx.Int32(2)]
                    l2p_off = st[fx.Int32(3)]
                    rcnt_off = st[fx.Int32(4)]
                    ema_off = st[fx.Int32(5)]
                    multi_off = ema_off + e_log

                    hot_logical = ms[fx.Int32(MIG_F_HOT_LOGICAL)]
                    victim_pid = dst_rank * fx.Int32(epr) + victim_slot
                    rc_h = st[rcnt_off + hot_logical]
                    if rc_h < max_rep:
                        h_l2p_base = l2p_off + hot_logical * max_rep
                        st[h_l2p_base + rc_h] = victim_pid
                        new_rc_h = rc_h + fx.Int32(1)
                        st[rcnt_off + hot_logical] = new_rc_h

                        h_lut_base = lut_off + hot_logical * fx.Int32(ROUTE_LUT_SLOTS)
                        for s in range_constexpr(ROUTE_LUT_SLOTS):
                            rep_idx = (fx.Int32(s) * new_rc_h) // fx.Int32(
                                ROUTE_LUT_SLOTS
                            )
                            st[h_lut_base + fx.Int32(s)] = st[h_l2p_base + rep_idx]

                        if rc_h == fx.Int32(1):
                            n_multi = st[fx.Int32(6)]
                            st[multi_off + n_multi] = hot_logical
                            st[fx.Int32(6)] = n_multi + fx.Int32(1)

                    ms[fx.Int32(MIG_F_COPY_ACTIVE)] = fx.Int32(0)
                    ms[fx.Int32(MIG_F_WG_DONE)] = fx.Int32(0)
                    ms[fx.Int32(MIG_F_STATE)] = fx.Int32(MIG_IDLE)
                    t1 = memrealtime()
                    tel = ptr_buf_tensor(arg_telemetry, fx.Int64)
                    tel[fx.Int32(TEL_COMMIT_COPY_TICKS)] = tel[
                        fx.Int32(TEL_COMMIT_COPY_TICKS)
                    ] + (t1 - t0)

    @flyc.jit
    def launch_wait(
        dev_comm: fx.Int64,
        arg_route_state: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_sig_counts: fx.Int64,
        arg_telemetry: fx.Int64,
        expected_layer_id: fx.Int32,
        force_flag: fx.Int32,
        stream: fx.Stream,
    ):
        _commit_wait(
            dev_comm,
            arg_route_state,
            arg_mig_state,
            arg_sig_counts,
            arg_telemetry,
            expected_layer_id,
            force_flag,
        ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    @flyc.jit
    def launch_copy(
        arg_route_state: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_local_staging_base: fx.Int64,
        arg_layer_ptrs: fx.Int64,
        arg_layer_strides: fx.Int64,
        arg_telemetry: fx.Int64,
        stream: fx.Stream,
    ):
        _commit_copy_publish(
            arg_route_state,
            arg_mig_state,
            arg_local_staging_base,
            arg_layer_ptrs,
            arg_layer_strides,
            arg_telemetry,
        ).launch(grid=(copy_wgs, 1, 1), block=(_COPY_THREADS, 1, 1), stream=stream)

    return launch_wait, launch_copy


@functools.cache
def _build_fused_lplb_eplb_kernel(
    rank: int,
    world_size: int,
    epr: int,
    queue_id: int,
    slot_bytes: int,
    region_offs: tuple[int, int, int, int],
    region_sizes: tuple[int, int, int, int],
    phys_cnt_stride: int,
    slot_direct: bool,
    copy_wgs: int = _FUSED_COPY_WGS,
):
    """Single-launch fused GPU kernel combining LPLB ``route_state_update`` and the
    complete kernel-initiated Async SDMA EPLB FSM (``commit`` + ``elect_and_quiesce`` +
    ``submit_async``) with zero host scheduling logic and full CUDA Graph compatibility.

    Grid: ``(copy_wgs, 1, 1)``, Block: ``(256, 1, 1)`` (``copy_wgs <= num_cu`` guarantees
    100% co-residency on gfx950).

    Execution flow inside ONE launch:
      1. ``bid == 0`` runs Phase 1 (``fast_eplb_update_device``): reads exact peer ``phys_cnt``
         from the 4-slot dispatch ring, updates logical EMA and routing LUT, increments ``st[7]``.
      2. ``bid == 0`` checks Phase 2 (Commit): if ``state == COPYING`` for ``layer_id`` and
         ``step_cnt >= commit_step``:
         - ``src_rank`` quiets SDMA queue ``queue_id``.
         - ``dst_rank`` waits SDMA signal, acquires system memory, broadcasts ``DECISION = 2``
           so all ``copy_wgs`` WGs copy staging -> live weights in parallel, and the last WG
           publishes ``victim_pid`` into ``route_state`` and transitions ``COPYING -> IDLE``.
         - Non-dst ranks publish the identical ``route_state`` update, set ``IDLE``, and
           broadcast ``DECISION = 1`` (skip copy).
      3. Otherwise (no commit on this step), ``bid == 0`` runs:
         - Phase 3 (Elect & Quiesce, all 256 threads in parallel): on LPLB update steps when
           ``state == IDLE``, runs the 0-comm deterministic 4-gate election and quiesces the
           cold victim slot (``IDLE -> QUIESCED``).
         - Phase 4 (Submit Async SDMA, ``tid == 0``): if ``state == QUIESCED`` for ``layer_id``,
           ``src_rank`` posts non-blocking aggregated SDMA puts on ``queue_id`` and transitions
           ``QUIESCED -> COPYING``.
         - Broadcasts ``DECISION = 1`` (skip copy).
      4. All ``copy_wgs`` WGs arrive at ``MIG_F_WG_DONE``; the last exiting WG resets
         ``MIG_F_WG_DONE = 0`` and ``MIG_F_COPY_ACTIVE = 0`` before kernel exit, guaranteeing
         a clean zeroed state for the next launch on the stream.
    """
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import const_expr, range_constexpr, rocdl
    from flydsl.expr.typing import T
    import mori.cco.device.flydsl as cco
    from ._vendor.waveops import _wave_inclusive_scan_i32

    ws = int(world_size)
    wg_size = 256
    num_waves = 4
    n_copy_wgs = int(copy_wgs)

    lanes_per_rank = 64
    while lanes_per_rank > 1 and (ws * lanes_per_rank > wg_size):
        lanes_per_rank //= 2
    cols_per_lane = wg_size // lanes_per_rank
    red_dists = tuple(1 << b for b in range(lanes_per_rank.bit_length() - 2, -1, -1))

    rloads_bytes = ws * wg_size * 8
    final_rloads_off = rloads_bytes
    hot_red_off = final_rloads_off + ws * 8
    vic_red_off = hot_red_off + num_waves * 16
    multi_cnt_off = vic_red_off + num_waves * 20
    elect_lds_bytes = ((multi_cnt_off + num_waves * 4 + 15) // 16) * 16
    # Share the same LDS region between Phase 1 (32 KB LPLB solver) and Phase 3 (ElectLds);
    # first 16 bytes hold the per-WG broadcast word `lds_dec`.
    total_lds_bytes = 16 + max(8192 * 4, elect_lds_bytes)

    @fx.struct
    class FusedLds:
        buf: fx.Array[fx.Int8, total_lds_bytes, 16]

    def _lds_load_i64(byte_addr_i32):
        ptr = fx.inttoptr(
            fx.PointerType.get(T.i64, fx.AddressSpace.Shared, 8),
            fx.Int32(byte_addr_i32),
        )
        return fx.Int64(fx.ptr_load(ptr))

    def _lds_store_i64(byte_addr_i32, val_i64):
        ptr = fx.inttoptr(
            fx.PointerType.get(T.i64, fx.AddressSpace.Shared, 8),
            fx.Int32(byte_addr_i32),
        )
        fx.ptr_store(fx.Int64(val_i64), ptr)

    def _lds_load_i32(byte_addr_i32):
        ptr = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4),
            fx.Int32(byte_addr_i32),
        )
        return fx.Int32(fx.ptr_load(ptr))

    def _lds_store_i32(byte_addr_i32, val_i32):
        ptr = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4),
            fx.Int32(byte_addr_i32),
        )
        fx.ptr_store(fx.Int32(val_i32), ptr)

    def _bperm_i32(val_i32, src_lane_i32):
        return fx.Int32(rocdl.ds_bpermute(T.i32, src_lane_i32 * fx.Int32(4), val_i32))

    def _bperm_i64(val_i64, src_lane_i32):
        lo = fx.Int32(val_i64 & fx.Int64(0xFFFFFFFF))
        hi = fx.Int32((val_i64 >> fx.Int64(32)) & fx.Int64(0xFFFFFFFF))
        p_lo = _bperm_i32(lo, src_lane_i32)
        p_hi = _bperm_i32(hi, src_lane_i32)
        return (fx.Int64(p_hi) << fx.Int64(32)) | (
            fx.Int64(p_lo) & fx.Int64(0xFFFFFFFF)
        )

    @flyc.kernel(
        name=(
            f"mega_moe_fused_lplb_eplb_r{rank}_w{ws}_e{int(epr)}_q{queue_id}"
            f"_ps{int(phys_cnt_stride)}_d{int(slot_direct)}_g{n_copy_wgs}_v2"
        ),
        known_block_size=[wg_size, 1, 1],
    )
    def _fused_lplb_eplb(
        dev_comm: fx.Int64,
        arg_route_state: fx.Int64,
        arg_p2p_phys: fx.Int64,
        arg_expected: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_sig_counts: fx.Int64,
        arg_layer_gate: fx.Int64,
        arg_policy_cfg: fx.Int64,
        arg_p2p_staging: fx.Int64,
        arg_local_staging_base: fx.Int64,
        arg_layer_ptrs: fx.Int64,
        arg_layer_strides: fx.Int64,
        arg_dp_ptrs: fx.Int64,
        arg_telemetry: fx.Int64,
        layer_id: fx.Int32,
        arg_algo_override: fx.Int32,
        arg_sbm_q4_override: fx.Int32,
        arg_num_passes: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        lane = tid & fx.Int32(63)
        wave_id = tid >> fx.Int32(6)
        lds = fx.SharedAllocator().allocate(FusedLds).peek()
        lds_base_i32 = fx.Int32(fx.ptrtoint(lds.buf.ptr))
        lds_work_i32 = lds_base_i32 + fx.Int32(16)
        lds_work_i64 = fx.Int64(fx.ptrtoint(lds.buf.ptr)) + fx.Int64(16)

        st = ptr_buf_tensor(arg_route_state, fx.Int32)
        ms = ptr_buf_tensor(arg_mig_state, fx.Int32)
        tel = ptr_buf_tensor(arg_telemetry, fx.Int64)

        dec = fx.Int32(1)
        if bid == fx.Int32(0):
            # Snapshot pre-Phase-1 step_cnt / policy before fast_eplb_update_device increments st[7].
            algo_pre = (arg_algo_override >= fx.Int32(0)).select(
                arg_algo_override, st[fx.Int32(8)]
            )
            umask_pre = st[fx.Int32(9)]
            step_before = st[fx.Int32(7)]
            is_active = algo_pre != fx.Int32(LPLB_ALGO_OFF)
            did_lplb_update = is_active & ((step_before & umask_pre) == fx.Int32(0))
            fx.barrier()

            # ---- Phase 1: LPLB route_state_update ----
            fast_eplb_update_device(
                tid,
                lds_work_i64,
                arg_route_state,
                npes=ws,
                epr=epr,
                arg_p2p_phys=arg_p2p_phys,
                arg_expected=arg_expected,
                phys_cnt_stride=phys_cnt_stride,
                num_slots=ROUTE_LUT_SLOTS,
                pb=wg_size,
                slot_direct=slot_direct,
                arg_algo_override=arg_algo_override,
                arg_sbm_q4_override=arg_sbm_q4_override,
                arg_num_passes=arg_num_passes,
            )
            fx.barrier()

            # ---- Phase 2: Commit check (if an async SDMA migration on this layer is due) ----
            state = ms[fx.Int32(MIG_F_STATE)]
            cur_layer = ms[fx.Int32(MIG_F_LAYER_ID)]
            commit_step = ms[fx.Int32(MIG_F_COMMIT_STEP)]
            step_after = st[fx.Int32(7)]
            commit_ready = (
                (state == fx.Int32(MIG_COPYING))
                & (cur_layer == layer_id)
                & (step_after >= commit_step)
            )
            decision = fx.Int32(1)

            if commit_ready:
                if tid == fx.Int32(0):
                    t0_c = memrealtime()
                    src_rank = ms[fx.Int32(MIG_F_SRC_RANK)]
                    dst_rank = ms[fx.Int32(MIG_F_DST_RANK)]
                    victim_slot = ms[fx.Int32(MIG_F_VICTIM_SLOT)]
                    sdma = cco.DevComm(dev_comm).sdma()
                    if src_rank == fx.Int32(rank):
                        sdma.quiet_queue(dst_rank, fx.Int32(queue_id))
                    if dst_rank == fx.Int32(rank):
                        sig_t = ptr_buf_tensor(arg_sig_counts, fx.Int64)
                        sig_expected = sig_t[src_rank * fx.Int32(ws) + dst_rank]
                        sdma.wait_signal(src_rank, fx.Int32(queue_id), sig_expected)
                        comm_ops.fence_system_acquire()
                        decision = fx.Int32(2)
                    else:
                        e_log_p = st[fx.Int32(0)]
                        max_rep_p = st[fx.Int32(1)]
                        lut_off_p = st[fx.Int32(2)]
                        l2p_off_p = st[fx.Int32(3)]
                        rcnt_off_p = st[fx.Int32(4)]
                        ema_off_p = st[fx.Int32(5)]
                        multi_off_p = ema_off_p + e_log_p
                        hot_logical_p = ms[fx.Int32(MIG_F_HOT_LOGICAL)]
                        victim_pid_p = dst_rank * fx.Int32(epr) + victim_slot
                        rc_h_p = st[rcnt_off_p + hot_logical_p]
                        if rc_h_p < max_rep_p:
                            h_l2p_p = l2p_off_p + hot_logical_p * max_rep_p
                            st[h_l2p_p + rc_h_p] = victim_pid_p
                            new_rc_p = rc_h_p + fx.Int32(1)
                            st[rcnt_off_p + hot_logical_p] = new_rc_p
                            h_lut_p = lut_off_p + hot_logical_p * fx.Int32(
                                ROUTE_LUT_SLOTS
                            )
                            for s in range_constexpr(ROUTE_LUT_SLOTS):
                                rep_idx = (fx.Int32(s) * new_rc_p) // fx.Int32(
                                    ROUTE_LUT_SLOTS
                                )
                                st[h_lut_p + fx.Int32(s)] = st[h_l2p_p + rep_idx]
                            if rc_h_p == fx.Int32(1):
                                n_multi_p = st[fx.Int32(6)]
                                st[multi_off_p + n_multi_p] = hot_logical_p
                                st[fx.Int32(6)] = n_multi_p + fx.Int32(1)
                        ms[fx.Int32(MIG_F_STATE)] = fx.Int32(MIG_IDLE)
                        decision = fx.Int32(1)
                    t1_c = memrealtime()
                    tel[fx.Int32(TEL_COMMIT_CALLS)] = tel[
                        fx.Int32(TEL_COMMIT_CALLS)
                    ] + fx.Int64(1)
                    tel[fx.Int32(TEL_COMMIT_ACTIVE)] = tel[
                        fx.Int32(TEL_COMMIT_ACTIVE)
                    ] + fx.Int64(1)
                    tel[fx.Int32(TEL_COMMIT_WAIT_TICKS)] = tel[
                        fx.Int32(TEL_COMMIT_WAIT_TICKS)
                    ] + (t1_c - t0_c)
            else:
                # ---- Phase 3: 4-gate 0-comm Elect & Quiesce (all 256 threads in parallel) ----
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

                interval_ok = fx.Int32(1)
                if elect_interval > fx.Int32(1):
                    q_iv = step_before // elect_interval
                    if step_before != q_iv * elect_interval:
                        interval_ok = fx.Int32(0)

                t0_e = fx.Int64(0)
                if tid == fx.Int32(0):
                    t0_e = memrealtime()

                lg = ptr_buf_tensor(arg_layer_gate, fx.Int32)
                lg_base = layer_id * fx.Int32(2)

                if (
                    (state == fx.Int32(MIG_IDLE))
                    & did_lplb_update
                    & (interval_ok != fx.Int32(0))
                ):
                    cooldown_until = lg[lg_base + fx.Int32(1)]
                    in_cooldown = step_after < cooldown_until
                    if in_cooldown & (min_skew_streak >= fx.Int32(1)):
                        if tid == fx.Int32(0):
                            lg[lg_base] = fx.Int32(0)
                            ms[fx.Int32(MIG_F_SKEW_STREAK)] = fx.Int32(0)
                    else:
                        e_log = st[fx.Int32(0)]
                        max_rep = st[fx.Int32(1)]
                        lut_off = st[fx.Int32(2)]
                        l2p_off = st[fx.Int32(3)]
                        rcnt_off = st[fx.Int32(4)]
                        ema_off = st[fx.Int32(5)]
                        multi_off = ema_off + e_log

                        for r in range_constexpr(ws):
                            _lds_store_i64(
                                lds_work_i32
                                + (fx.Int32(r * wg_size) + tid) * fx.Int32(8),
                                fx.Int64(0),
                            )

                        for e in range(tid, e_log, fx.Int32(wg_size)):
                            e = fx.Int32(e)
                            rc = st[rcnt_off + e]
                            em = st[ema_off + e]
                            if (rc >= fx.Int32(1)) & (em > fx.Int32(0)):
                                if rc == fx.Int32(1):
                                    p = st[l2p_off + e * max_rep]
                                    if p >= fx.Int32(0):
                                        pr = p // fx.Int32(epr)
                                        addr = lds_work_i32 + (
                                            pr * fx.Int32(wg_size) + tid
                                        ) * fx.Int32(8)
                                        _lds_store_i64(
                                            addr, _lds_load_i64(addr) + fx.Int64(em)
                                        )
                                else:
                                    share = fx.Int64(0)
                                    if rc == fx.Int32(2):
                                        share = fx.Int64(em >> fx.Int32(1))
                                    else:
                                        share = fx.Int64(em // rc)
                                    e_l2p = l2p_off + e * max_rep
                                    for j in range(fx.Int32(0), rc, fx.Int32(1)):
                                        j = fx.Int32(j)
                                        p = st[e_l2p + j]
                                        if p >= fx.Int32(0):
                                            pr = p // fx.Int32(epr)
                                            addr = lds_work_i32 + (
                                                pr * fx.Int32(wg_size) + tid
                                            ) * fx.Int32(8)
                                            _lds_store_i64(
                                                addr, _lds_load_i64(addr) + share
                                            )

                        fx.barrier()
                        r_red = tid // fx.Int32(lanes_per_rank)
                        c_red = tid & fx.Int32(lanes_per_rank - 1)
                        acc = fx.Int64(0)
                        if r_red < fx.Int32(ws):
                            row_base = lds_work_i32 + r_red * fx.Int32(wg_size * 8)
                            for k in range_constexpr(cols_per_lane):
                                col = c_red + fx.Int32(k * lanes_per_rank)
                                acc = acc + _lds_load_i64(row_base + col * fx.Int32(8))
                        for dist in red_dists:
                            acc = acc + _bperm_i64(acc, lane ^ fx.Int32(dist))
                        if (r_red < fx.Int32(ws)) & (c_red == fx.Int32(0)):
                            _lds_store_i64(
                                lds_work_i32
                                + fx.Int32(final_rloads_off)
                                + r_red * fx.Int32(8),
                                acc,
                            )
                        fx.barrier()

                        total_ema = fx.Int64(0)
                        max_rload = fx.Int64(-1)
                        hottest_rank = fx.Int32(-1)
                        for r in range_constexpr(ws):
                            rl = _lds_load_i64(
                                lds_work_i32 + fx.Int32(final_rloads_off + r * 8)
                            )
                            total_ema = total_ema + rl
                            if rl > max_rload:
                                max_rload = rl
                                hottest_rank = fx.Int32(r)

                        skew_ok = (total_ema >= fx.Int64(min_total_ema)) & (
                            max_rload * fx.Int64(ws) * fx.Int64(skew_den)
                            >= total_ema * fx.Int64(skew_num)
                        )
                        if tid == fx.Int32(0):
                            prev_streak = lg[lg_base]
                            upd_streak = fx.Int32(0)
                            if skew_ok:
                                upd_streak = prev_streak + fx.Int32(1)
                            lg[lg_base] = upd_streak
                            ms[fx.Int32(MIG_F_SKEW_STREAK)] = upd_streak
                            _lds_store_i32(
                                lds_work_i32 + fx.Int32(hot_red_off), upd_streak
                            )
                        fx.barrier()
                        new_streak = _lds_load_i32(lds_work_i32 + fx.Int32(hot_red_off))

                        gates_ok = (
                            (not in_cooldown)
                            & (hottest_rank >= fx.Int32(0))
                            & (total_ema >= fx.Int64(min_total_ema))
                            & (
                                (min_skew_streak <= fx.Int32(0))
                                | (new_streak >= min_skew_streak)
                            )
                        )
                        if gates_ok:
                            hot_e = fx.Int32(-1)
                            hot_em = fx.Int32(0)
                            hot_rc = fx.Int32(1)
                            src_pid_best = fx.Int32(-1)

                            for e in range(tid, e_log, fx.Int32(wg_size)):
                                e = fx.Int32(e)
                                rc = st[rcnt_off + e]
                                em = st[ema_off + e]
                                if (
                                    (rc >= fx.Int32(1))
                                    & (rc < max_rep)
                                    & (em > fx.Int32(0))
                                ):
                                    e_l2p = l2p_off + e * max_rep
                                    on_hot = fx.Int32(0)
                                    cand_src_pid = fx.Int32(-1)
                                    for j in range(fx.Int32(0), rc, fx.Int32(1)):
                                        j = fx.Int32(j)
                                        p = st[e_l2p + j]
                                        if p >= fx.Int32(0):
                                            pr = p // fx.Int32(epr)
                                            if (pr == hottest_rank) & (
                                                on_hot == fx.Int32(0)
                                            ):
                                                on_hot = fx.Int32(1)
                                                cand_src_pid = p
                                    if on_hot != fx.Int32(0):
                                        better = fx.Int32(0)
                                        if hot_e < fx.Int32(0):
                                            better = fx.Int32(1)
                                        else:
                                            lhs = fx.Int64(em) * fx.Int64(hot_rc)
                                            rhs = fx.Int64(hot_em) * fx.Int64(rc)
                                            if (lhs > rhs) | (
                                                (lhs == rhs) & (e < hot_e)
                                            ):
                                                better = fx.Int32(1)
                                        if better != fx.Int32(0):
                                            hot_e = e
                                            hot_em = em
                                            hot_rc = rc
                                            src_pid_best = cand_src_pid

                            for dist in (32, 16, 8, 4, 2, 1):
                                o_lane = lane ^ fx.Int32(dist)
                                o_e = _bperm_i32(hot_e, o_lane)
                                o_em = _bperm_i32(hot_em, o_lane)
                                o_rc = _bperm_i32(hot_rc, o_lane)
                                o_pid = _bperm_i32(src_pid_best, o_lane)
                                take = fx.Int32(0)
                                if o_e >= fx.Int32(0):
                                    if hot_e < fx.Int32(0):
                                        take = fx.Int32(1)
                                    else:
                                        lhs = fx.Int64(o_em) * fx.Int64(hot_rc)
                                        rhs = fx.Int64(hot_em) * fx.Int64(o_rc)
                                        if (lhs > rhs) | ((lhs == rhs) & (o_e < hot_e)):
                                            take = fx.Int32(1)
                                if take != fx.Int32(0):
                                    hot_e = o_e
                                    hot_em = o_em
                                    hot_rc = o_rc
                                    src_pid_best = o_pid

                            if lane == fx.Int32(0):
                                wb = (
                                    lds_work_i32
                                    + fx.Int32(hot_red_off)
                                    + wave_id * fx.Int32(16)
                                )
                                _lds_store_i32(wb, hot_e)
                                _lds_store_i32(wb + fx.Int32(4), hot_em)
                                _lds_store_i32(wb + fx.Int32(8), hot_rc)
                                _lds_store_i32(wb + fx.Int32(12), src_pid_best)
                            fx.barrier()
                            hot_e = fx.Int32(-1)
                            hot_em = fx.Int32(0)
                            hot_rc = fx.Int32(1)
                            src_pid_best = fx.Int32(-1)
                            for w in range_constexpr(num_waves):
                                wb = lds_work_i32 + fx.Int32(hot_red_off + w * 16)
                                o_e = _lds_load_i32(wb)
                                o_em = _lds_load_i32(wb + fx.Int32(4))
                                o_rc = _lds_load_i32(wb + fx.Int32(8))
                                o_pid = _lds_load_i32(wb + fx.Int32(12))
                                if o_e >= fx.Int32(0):
                                    take = fx.Int32(0)
                                    if hot_e < fx.Int32(0):
                                        take = fx.Int32(1)
                                    else:
                                        lhs = fx.Int64(o_em) * fx.Int64(hot_rc)
                                        rhs = fx.Int64(hot_em) * fx.Int64(o_rc)
                                        if (lhs > rhs) | ((lhs == rhs) & (o_e < hot_e)):
                                            take = fx.Int32(1)
                                    if take != fx.Int32(0):
                                        hot_e = o_e
                                        hot_em = o_em
                                        hot_rc = o_rc
                                        src_pid_best = o_pid

                            if hot_e >= fx.Int32(0):
                                hot_rank_mask = fx.Int32(0)
                                hot_l2p = l2p_off + hot_e * max_rep
                                for j in range(fx.Int32(0), hot_rc, fx.Int32(1)):
                                    j = fx.Int32(j)
                                    p = st[hot_l2p + j]
                                    if p >= fx.Int32(0):
                                        pr = p // fx.Int32(epr)
                                        hot_rank_mask = hot_rank_mask | (
                                            fx.Int32(1) << pr
                                        )

                                vic_e = fx.Int32(-1)
                                vic_em = fx.Int32(0)
                                vic_rc = fx.Int32(2)
                                vic_pid = fx.Int32(-1)
                                vic_pos = fx.Int32(-1)

                                for e in range(tid, e_log, fx.Int32(wg_size)):
                                    e = fx.Int32(e)
                                    rc = st[rcnt_off + e]
                                    if (e != hot_e) & (rc >= fx.Int32(2)):
                                        em = st[ema_off + e]
                                        e_l2p = l2p_off + e * max_rep
                                        cand_pid = fx.Int32(-1)
                                        cand_pos = fx.Int32(-1)
                                        cand_rload = fx.Int64(0)
                                        for j in range(fx.Int32(0), rc, fx.Int32(1)):
                                            j = fx.Int32(j)
                                            p = st[e_l2p + j]
                                            if p >= fx.Int32(0):
                                                pr = p // fx.Int32(epr)
                                                if (
                                                    hot_rank_mask & (fx.Int32(1) << pr)
                                                ) == fx.Int32(0):
                                                    rl_pr = _lds_load_i64(
                                                        lds_work_i32
                                                        + fx.Int32(final_rloads_off)
                                                        + pr * fx.Int32(8)
                                                    )
                                                    cold_ok = (
                                                        min_skew_streak <= fx.Int32(0)
                                                    ) | (
                                                        rl_pr * fx.Int64(ws)
                                                        <= total_ema
                                                    )
                                                    if cold_ok:
                                                        if (cand_pid < fx.Int32(0)) | (
                                                            rl_pr < cand_rload
                                                        ):
                                                            cand_pid = p
                                                            cand_pos = j
                                                            cand_rload = rl_pr
                                        if cand_pid >= fx.Int32(0):
                                            better_v = fx.Int32(0)
                                            if vic_e < fx.Int32(0):
                                                better_v = fx.Int32(1)
                                            else:
                                                lhs_v = fx.Int64(em) * fx.Int64(
                                                    vic_rc - fx.Int32(1)
                                                )
                                                rhs_v = fx.Int64(vic_em) * fx.Int64(
                                                    rc - fx.Int32(1)
                                                )
                                                if (lhs_v < rhs_v) | (
                                                    (lhs_v == rhs_v) & (e < vic_e)
                                                ):
                                                    better_v = fx.Int32(1)
                                            if better_v != fx.Int32(0):
                                                vic_e = e
                                                vic_em = em
                                                vic_rc = rc
                                                vic_pid = cand_pid
                                                vic_pos = cand_pos

                                for dist in (32, 16, 8, 4, 2, 1):
                                    o_lane = lane ^ fx.Int32(dist)
                                    o_e = _bperm_i32(vic_e, o_lane)
                                    o_em = _bperm_i32(vic_em, o_lane)
                                    o_rc = _bperm_i32(vic_rc, o_lane)
                                    o_pid = _bperm_i32(vic_pid, o_lane)
                                    o_pos = _bperm_i32(vic_pos, o_lane)
                                    take = fx.Int32(0)
                                    if o_e >= fx.Int32(0):
                                        if vic_e < fx.Int32(0):
                                            take = fx.Int32(1)
                                        else:
                                            lhs_v = fx.Int64(o_em) * fx.Int64(
                                                vic_rc - fx.Int32(1)
                                            )
                                            rhs_v = fx.Int64(vic_em) * fx.Int64(
                                                o_rc - fx.Int32(1)
                                            )
                                            if (lhs_v < rhs_v) | (
                                                (lhs_v == rhs_v) & (o_e < vic_e)
                                            ):
                                                take = fx.Int32(1)
                                    if take != fx.Int32(0):
                                        vic_e = o_e
                                        vic_em = o_em
                                        vic_rc = o_rc
                                        vic_pid = o_pid
                                        vic_pos = o_pos

                                if lane == fx.Int32(0):
                                    wb = (
                                        lds_work_i32
                                        + fx.Int32(vic_red_off)
                                        + wave_id * fx.Int32(20)
                                    )
                                    _lds_store_i32(wb, vic_e)
                                    _lds_store_i32(wb + fx.Int32(4), vic_em)
                                    _lds_store_i32(wb + fx.Int32(8), vic_rc)
                                    _lds_store_i32(wb + fx.Int32(12), vic_pid)
                                    _lds_store_i32(wb + fx.Int32(16), vic_pos)
                                fx.barrier()
                                vic_e = fx.Int32(-1)
                                vic_em = fx.Int32(0)
                                vic_rc = fx.Int32(2)
                                vic_pid = fx.Int32(-1)
                                vic_pos = fx.Int32(-1)
                                for w in range_constexpr(num_waves):
                                    wb = lds_work_i32 + fx.Int32(vic_red_off + w * 20)
                                    o_e = _lds_load_i32(wb)
                                    o_em = _lds_load_i32(wb + fx.Int32(4))
                                    o_rc = _lds_load_i32(wb + fx.Int32(8))
                                    o_pid = _lds_load_i32(wb + fx.Int32(12))
                                    o_pos = _lds_load_i32(wb + fx.Int32(16))
                                    if o_e >= fx.Int32(0):
                                        take = fx.Int32(0)
                                        if vic_e < fx.Int32(0):
                                            take = fx.Int32(1)
                                        else:
                                            lhs_v = fx.Int64(o_em) * fx.Int64(
                                                vic_rc - fx.Int32(1)
                                            )
                                            rhs_v = fx.Int64(vic_em) * fx.Int64(
                                                o_rc - fx.Int32(1)
                                            )
                                            if (lhs_v < rhs_v) | (
                                                (lhs_v == rhs_v) & (o_e < vic_e)
                                            ):
                                                take = fx.Int32(1)
                                        if take != fx.Int32(0):
                                            vic_e = o_e
                                            vic_em = o_em
                                            vic_rc = o_rc
                                            vic_pid = o_pid
                                            vic_pos = o_pos

                                ratio_ok = (
                                    (vic_e >= fx.Int32(0))
                                    & (src_pid_best >= fx.Int32(0))
                                    & (
                                        fx.Int64(hot_em)
                                        * fx.Int64(vic_rc - fx.Int32(1))
                                        * fx.Int64(min_ratio_den)
                                        >= fx.Int64(vic_em)
                                        * fx.Int64(hot_rc + fx.Int32(1))
                                        * fx.Int64(min_ratio_num)
                                    )
                                )
                                if ratio_ok:
                                    new_rc_v = vic_rc - fx.Int32(1)
                                    n_multi = fx.Int32(0)
                                    base_e = fx.Int32(0)
                                    while base_e < e_log:
                                        e = base_e + tid
                                        is_m = fx.Int32(0)
                                        if e < e_log:
                                            rc_eff = (e == vic_e).select(
                                                new_rc_v, st[rcnt_off + e]
                                            )
                                            if rc_eff > fx.Int32(1):
                                                is_m = fx.Int32(1)
                                        incl = _wave_inclusive_scan_i32(is_m, lane)
                                        w_tot = _bperm_i32(incl, fx.Int32(63))
                                        w_off = fx.Int32(0)
                                        chunk_tot = w_tot
                                        if lane == fx.Int32(0):
                                            _lds_store_i32(
                                                lds_work_i32
                                                + fx.Int32(multi_cnt_off)
                                                + wave_id * fx.Int32(4),
                                                w_tot,
                                            )
                                        fx.barrier()
                                        chunk_tot = fx.Int32(0)
                                        for w in range_constexpr(num_waves):
                                            wc = _lds_load_i32(
                                                lds_work_i32
                                                + fx.Int32(multi_cnt_off + w * 4)
                                            )
                                            w_off = (fx.Int32(w) < wave_id).select(
                                                w_off + wc, w_off
                                            )
                                            chunk_tot = chunk_tot + wc
                                        fx.barrier()
                                        if is_m != fx.Int32(0):
                                            st[
                                                multi_off
                                                + n_multi
                                                + w_off
                                                + incl
                                                - fx.Int32(1)
                                            ] = e
                                        n_multi = n_multi + chunk_tot
                                        base_e = base_e + fx.Int32(wg_size)
                                    fx.barrier()

                                    if tid == fx.Int32(0):
                                        src_rank = src_pid_best // fx.Int32(epr)
                                        src_slot = src_pid_best - src_rank * fx.Int32(
                                            epr
                                        )
                                        dst_rank = vic_pid // fx.Int32(epr)
                                        victim_slot = vic_pid - dst_rank * fx.Int32(epr)
                                        v_l2p_base = l2p_off + vic_e * max_rep
                                        for j in range(vic_pos, new_rc_v, fx.Int32(1)):
                                            j = fx.Int32(j)
                                            st[v_l2p_base + j] = st[
                                                v_l2p_base + j + fx.Int32(1)
                                            ]
                                        st[v_l2p_base + new_rc_v] = fx.Int32(-1)
                                        st[rcnt_off + vic_e] = new_rc_v

                                        v_lut_base = lut_off + vic_e * fx.Int32(
                                            ROUTE_LUT_SLOTS
                                        )
                                        for s in range_constexpr(ROUTE_LUT_SLOTS):
                                            rep_idx = (
                                                fx.Int32(s) * new_rc_v
                                            ) // fx.Int32(ROUTE_LUT_SLOTS)
                                            st[v_lut_base + fx.Int32(s)] = st[
                                                v_l2p_base + rep_idx
                                            ]

                                        dp_ptrs = ptr_buf_tensor(arg_dp_ptrs, fx.Int64)
                                        dp_va = dp_ptrs[layer_id]
                                        if dp_va != fx.Int64(0):
                                            dp = ptr_buf_tensor(dp_va, fx.Int32)
                                            if dp[vic_e] == vic_pid:
                                                dp[vic_e] = st[v_l2p_base]

                                        st[fx.Int32(6)] = n_multi

                                        sig_t = ptr_buf_tensor(arg_sig_counts, fx.Int64)
                                        pair_idx = src_rank * fx.Int32(ws) + dst_rank
                                        new_sig = sig_t[pair_idx] + fx.Int64(1)
                                        sig_t[pair_idx] = new_sig

                                        seq = ms[fx.Int32(MIG_F_SEQ)]
                                        staging_slot = seq & fx.Int32(1)
                                        ms[fx.Int32(MIG_F_SEQ)] = seq + fx.Int32(1)

                                        ms[fx.Int32(MIG_F_LAYER_ID)] = layer_id
                                        ms[fx.Int32(MIG_F_HOT_LOGICAL)] = hot_e
                                        ms[fx.Int32(MIG_F_SRC_RANK)] = src_rank
                                        ms[fx.Int32(MIG_F_SRC_SLOT)] = src_slot
                                        ms[fx.Int32(MIG_F_DST_RANK)] = dst_rank
                                        ms[fx.Int32(MIG_F_VICTIM_SLOT)] = victim_slot
                                        ms[fx.Int32(MIG_F_COMMIT_STEP)] = (
                                            step_after + commit_delay
                                        )
                                        ms[fx.Int32(MIG_F_SIG_EXPECTED)] = fx.Int32(
                                            new_sig & fx.Int64(0xFFFFFFFF)
                                        )
                                        ms[fx.Int32(MIG_F_STAGING_SLOT)] = staging_slot
                                        ms[fx.Int32(MIG_F_VICTIM_LOGICAL)] = vic_e
                                        lg[lg_base] = fx.Int32(0)
                                        lg[lg_base + fx.Int32(1)] = (
                                            step_after + cooldown_steps
                                        )
                                        ms[fx.Int32(MIG_F_SKEW_STREAK)] = fx.Int32(0)
                                        ms[fx.Int32(MIG_F_COOLDOWN_UNTIL)] = (
                                            step_after + cooldown_steps
                                        )
                                        ms[fx.Int32(MIG_F_STATE)] = fx.Int32(
                                            MIG_QUIESCED
                                        )
                                        tel[fx.Int32(TEL_ELECTIONS_OK)] = tel[
                                            fx.Int32(TEL_ELECTIONS_OK)
                                        ] + fx.Int64(1)

                if tid == fx.Int32(0):
                    t1_e = memrealtime()
                    tel[fx.Int32(TEL_ELECT_CALLS)] = tel[
                        fx.Int32(TEL_ELECT_CALLS)
                    ] + fx.Int64(1)
                    tel[fx.Int32(TEL_ELECT_TICKS)] = tel[fx.Int32(TEL_ELECT_TICKS)] + (
                        t1_e - t0_e
                    )

                    # ---- Phase 4: Submit Async SDMA (immediately if QUIESCED for this layer) ----
                    t0_s = memrealtime()
                    state_now = ms[fx.Int32(MIG_F_STATE)]
                    cur_layer_now = ms[fx.Int32(MIG_F_LAYER_ID)]
                    did_submit = fx.Int32(0)
                    if (state_now == fx.Int32(MIG_QUIESCED)) & (
                        cur_layer_now == layer_id
                    ):
                        did_submit = fx.Int32(1)
                        src_rank = ms[fx.Int32(MIG_F_SRC_RANK)]
                        src_slot = ms[fx.Int32(MIG_F_SRC_SLOT)]
                        dst_rank = ms[fx.Int32(MIG_F_DST_RANK)]
                        staging_slot = ms[fx.Int32(MIG_F_STAGING_SLOT)]

                        if src_rank == fx.Int32(rank):
                            lptrs = ptr_buf_tensor(arg_layer_ptrs, fx.Int64)
                            lstrides = ptr_buf_tensor(arg_layer_strides, fx.Int64)
                            base_idx = cur_layer_now * fx.Int32(4)
                            if lptrs[base_idx] != fx.Int64(0):
                                comm_ops.fence_system_release()
                                p2p = ptr_buf_tensor(arg_p2p_staging, fx.Int64)
                                dst_slot_base = p2p[dst_rank] + fx.Int64(
                                    staging_slot
                                ) * fx.Int64(slot_bytes)
                                sdma = cco.DevComm(dev_comm).sdma()
                                for k in range_constexpr(4):
                                    src_va = (
                                        lptrs[base_idx + fx.Int32(k)]
                                        + fx.Int64(src_slot)
                                        * lstrides[base_idx + fx.Int32(k)]
                                    )
                                    dst_va = dst_slot_base + fx.Int64(region_offs[k])
                                    if const_expr(k < 3):
                                        sdma.put_ptr(
                                            dst_rank,
                                            dst_va,
                                            src_va,
                                            fx.Int64(region_sizes[k]),
                                            fx.Int32(queue_id),
                                            coop=cco.CoopScope.THREAD,
                                            local_signal=False,
                                            remote_signal=False,
                                            aggregate=True,
                                        )
                                    else:
                                        sdma.put_ptr(
                                            dst_rank,
                                            dst_va,
                                            src_va,
                                            fx.Int64(region_sizes[k]),
                                            fx.Int32(queue_id),
                                            coop=cco.CoopScope.THREAD,
                                            local_signal=True,
                                            remote_signal=True,
                                            aggregate=True,
                                        )
                                sdma.commit(
                                    dst_rank,
                                    fx.Int32(queue_id),
                                    coop=cco.CoopScope.THREAD,
                                )
                        ms[fx.Int32(MIG_F_STATE)] = fx.Int32(MIG_COPYING)
                    t1_s = memrealtime()
                    dt_s = t1_s - t0_s
                    tel[fx.Int32(TEL_SUBMIT_CALLS)] = tel[
                        fx.Int32(TEL_SUBMIT_CALLS)
                    ] + fx.Int64(1)
                    tel[fx.Int32(TEL_SUBMIT_TICKS)] = (
                        tel[fx.Int32(TEL_SUBMIT_TICKS)] + dt_s
                    )
                    if did_submit != fx.Int32(0):
                        tel[fx.Int32(TEL_SUBMIT_ACTIVE)] = tel[
                            fx.Int32(TEL_SUBMIT_ACTIVE)
                        ] + fx.Int64(1)
                        tel[fx.Int32(TEL_SUBMIT_ACTIVE_TICKS)] = (
                            tel[fx.Int32(TEL_SUBMIT_ACTIVE_TICKS)] + dt_s
                        )

            # Broadcast decision (1=done, 2=parallel copy on dst_rank) to all copy_wgs WGs.
            fx.barrier()
            if tid == fx.Int32(0):
                _lds_store_i32(lds_base_i32, decision)
                comm_ops.fence_agent_release()
                comm_ops.store_i32_global_agent_release(
                    arg_mig_state + fx.Int64(MIG_F_COPY_ACTIVE * 4), decision
                )
            fx.barrier()
            dec = _lds_load_i32(lds_base_i32)
        else:
            if tid == fx.Int32(0):
                d = fx.Int32(
                    comm_ops.load_i32_global_agent(
                        arg_mig_state + fx.Int64(MIG_F_COPY_ACTIVE * 4)
                    )
                )
                while d == fx.Int32(0):
                    rocdl.s_sleep(1)
                    d = fx.Int32(
                        comm_ops.load_i32_global_agent(
                            arg_mig_state + fx.Int64(MIG_F_COPY_ACTIVE * 4)
                        )
                    )
                comm_ops.fence_agent_acquire()
                _lds_store_i32(lds_base_i32, d)
            fx.barrier()
            dec = _lds_load_i32(lds_base_i32)

        # ---- Parallel multi-WG staging -> live weight copy (ONLY when dec == 2 on dst_rank) ----
        t0_cp = fx.Int64(0)
        if dec == fx.Int32(2):
            if tid == fx.Int32(0):
                t0_cp = memrealtime()
                comm_ops.fence_system_acquire()
            fx.barrier()

            cur_layer_cp = uniform_i32(ms[fx.Int32(MIG_F_LAYER_ID)])
            victim_slot_cp = uniform_i32(ms[fx.Int32(MIG_F_VICTIM_SLOT)])
            staging_slot_cp = uniform_i32(ms[fx.Int32(MIG_F_STAGING_SLOT)])
            lptrs = ptr_buf_tensor(arg_layer_ptrs, fx.Int64)
            lstrides = ptr_buf_tensor(arg_layer_strides, fx.Int64)
            src_slot_base = arg_local_staging_base + fx.Int64(
                staging_slot_cp
            ) * fx.Int64(slot_bytes)
            base_idx = cur_layer_cp * fx.Int32(4)
            global_tid = bid * fx.Int32(wg_size) + tid
            total_threads = fx.Int32(n_copy_wgs * wg_size)

            for k in range_constexpr(4):
                nbytes_k = int(region_sizes[k])
                src_va = uniform_i64(src_slot_base + fx.Int64(region_offs[k]))
                dst_va = uniform_i64(
                    lptrs[base_idx + fx.Int32(k)]
                    + fx.Int64(victim_slot_cp) * lstrides[base_idx + fx.Int32(k)]
                )
                if const_expr((nbytes_k % 16) == 0):
                    nvec_k = nbytes_k // 16
                    s_vec = ptr_buf_tensor(src_va, fx.Int32, unit_elems=4)
                    d_vec = ptr_buf_tensor(dst_va, fx.Int32, unit_elems=4)
                    for v in range(global_tid, fx.Int32(nvec_k), total_threads):
                        v = fx.Int32(v)
                        vec = buf_copy_load(
                            s_vec, v, fx.Int32, unit_elems=4, cache_modifier=FROM_MEMORY
                        )
                        buf_copy_store(
                            d_vec, v, vec, fx.Int32, unit_elems=4, cache_modifier=0
                        )
                elif const_expr((nbytes_k % 4) == 0):
                    nw_k = nbytes_k // 4
                    s_w = ptr_buf_tensor(src_va, fx.Int32)
                    d_w = ptr_buf_tensor(dst_va, fx.Int32)
                    for w in range(global_tid, fx.Int32(nw_k), total_threads):
                        w = fx.Int32(w)
                        val = buf_copy_load(
                            s_w, w, fx.Int32, cache_modifier=FROM_MEMORY
                        )
                        buf_copy_store(d_w, w, val, fx.Int32, cache_modifier=0)
                else:
                    s_b = ptr_buf_tensor(src_va, fx.Int8)
                    d_b = ptr_buf_tensor(dst_va, fx.Int8)
                    for b in range(global_tid, fx.Int32(nbytes_k), total_threads):
                        b = fx.Int32(b)
                        d_b[b] = s_b[b]

            fx.barrier()
            if tid == fx.Int32(0):
                rocdl.s_waitcnt(0)
                comm_ops.fence_agent_release()

        # ---- All copy_wgs WGs converge; last WG publishes (if dec==2) and resets handshake ----
        if tid == fx.Int32(0):
            old = fx.Int32(
                comm_ops.atomic_add_agent(
                    arg_mig_state + fx.Int64(MIG_F_WG_DONE * 4), fx.Int32(1)
                )
            )
            if old == fx.Int32(n_copy_wgs - 1):
                if dec == fx.Int32(2):
                    comm_ops.fence_agent_acquire()
                    dst_r = ms[fx.Int32(MIG_F_DST_RANK)]
                    v_slot = ms[fx.Int32(MIG_F_VICTIM_SLOT)]
                    e_log_p2 = st[fx.Int32(0)]
                    max_rep_p2 = st[fx.Int32(1)]
                    lut_off_p2 = st[fx.Int32(2)]
                    l2p_off_p2 = st[fx.Int32(3)]
                    rcnt_off_p2 = st[fx.Int32(4)]
                    ema_off_p2 = st[fx.Int32(5)]
                    multi_off_p2 = ema_off_p2 + e_log_p2
                    hot_logical_p2 = ms[fx.Int32(MIG_F_HOT_LOGICAL)]
                    victim_pid_p2 = dst_r * fx.Int32(epr) + v_slot
                    rc_h_p2 = st[rcnt_off_p2 + hot_logical_p2]
                    if rc_h_p2 < max_rep_p2:
                        h_l2p_p2 = l2p_off_p2 + hot_logical_p2 * max_rep_p2
                        st[h_l2p_p2 + rc_h_p2] = victim_pid_p2
                        new_rc_p2 = rc_h_p2 + fx.Int32(1)
                        st[rcnt_off_p2 + hot_logical_p2] = new_rc_p2
                        h_lut_p2 = lut_off_p2 + hot_logical_p2 * fx.Int32(
                            ROUTE_LUT_SLOTS
                        )
                        for s in range_constexpr(ROUTE_LUT_SLOTS):
                            rep_idx = (fx.Int32(s) * new_rc_p2) // fx.Int32(
                                ROUTE_LUT_SLOTS
                            )
                            st[h_lut_p2 + fx.Int32(s)] = st[h_l2p_p2 + rep_idx]
                        if rc_h_p2 == fx.Int32(1):
                            n_multi_p2 = st[fx.Int32(6)]
                            st[multi_off_p2 + n_multi_p2] = hot_logical_p2
                            st[fx.Int32(6)] = n_multi_p2 + fx.Int32(1)
                    ms[fx.Int32(MIG_F_STATE)] = fx.Int32(MIG_IDLE)
                    t1_cp = memrealtime()
                    tel[fx.Int32(TEL_COMMIT_COPY_TICKS)] = tel[
                        fx.Int32(TEL_COMMIT_COPY_TICKS)
                    ] + (t1_cp - t0_cp)
                comm_ops.fence_agent_release()
                comm_ops.store_i32_global_agent_release(
                    arg_mig_state + fx.Int64(MIG_F_WG_DONE * 4), fx.Int32(0)
                )
                comm_ops.store_i32_global_agent_release(
                    arg_mig_state + fx.Int64(MIG_F_COPY_ACTIVE * 4), fx.Int32(0)
                )

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        arg_route_state: fx.Int64,
        arg_p2p_phys: fx.Int64,
        arg_expected: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_sig_counts: fx.Int64,
        arg_layer_gate: fx.Int64,
        arg_policy_cfg: fx.Int64,
        arg_p2p_staging: fx.Int64,
        arg_local_staging_base: fx.Int64,
        arg_layer_ptrs: fx.Int64,
        arg_layer_strides: fx.Int64,
        arg_dp_ptrs: fx.Int64,
        arg_telemetry: fx.Int64,
        layer_id: fx.Int32,
        arg_algo_override: fx.Int32,
        arg_sbm_q4_override: fx.Int32,
        arg_num_passes: fx.Int32,
        stream: fx.Stream,
    ):
        _fused_lplb_eplb(
            dev_comm,
            arg_route_state,
            arg_p2p_phys,
            arg_expected,
            arg_mig_state,
            arg_sig_counts,
            arg_layer_gate,
            arg_policy_cfg,
            arg_p2p_staging,
            arg_local_staging_base,
            arg_layer_ptrs,
            arg_layer_strides,
            arg_dp_ptrs,
            arg_telemetry,
            layer_id,
            arg_algo_override,
            arg_sbm_q4_override,
            arg_num_passes,
        ).launch(grid=(n_copy_wgs, 1, 1), block=(wg_size, 1, 1), stream=stream)

    return launch


@functools.cache
def _build_submit_direct_kernel(
    rank: int,
    world_size: int,
    queue_id: int,
    region_sizes: tuple[int, int, int, int],
):
    """1-WG non-blocking kernel: direct non-staging SDMA put_ptr into peer live weight tensor."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl._mlir.dialects import rocdl
    from flydsl.expr import const_expr, range_constexpr
    import mori.cco.device.flydsl as cco

    ws = int(world_size)

    @flyc.kernel(
        name=f"eplb_mig_submit_direct_r{rank}_w{ws}_q{queue_id}_v2",
        known_block_size=[64, 1, 1],
    )
    def _submit_direct(
        dev_comm: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_peer_layer_ptrs: fx.Int64,
        arg_peer_layer_strides: fx.Int64,
        arg_p2p_drain_ack: fx.Int64,
        arg_telemetry: fx.Int64,
        expected_layer_id: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        if tid == fx.Int32(0):
            t0 = memrealtime()
            tel = ptr_buf_tensor(arg_telemetry, fx.Int64)
            ms = ptr_buf_tensor(arg_mig_state, fx.Int32)
            state = ms[fx.Int32(MIG_F_STATE)]
            cur_layer = ms[fx.Int32(MIG_F_LAYER_ID)]
            layer_match = (expected_layer_id < fx.Int32(0)) | (
                cur_layer == expected_layer_id
            )
            did_active = fx.Int32(0)
            if (state == fx.Int32(MIG_QUIESCED)) & layer_match:
                did_active = fx.Int32(1)
                src_rank = ms[fx.Int32(MIG_F_SRC_RANK)]
                src_slot = ms[fx.Int32(MIG_F_SRC_SLOT)]
                dst_rank = ms[fx.Int32(MIG_F_DST_RANK)]
                victim_slot = ms[fx.Int32(MIG_F_VICTIM_SLOT)]
                mig_seq = fx.Int64(ms[fx.Int32(MIG_F_SEQ)])
                p_ack = ptr_buf_tensor(arg_p2p_drain_ack, fx.Int64)

                # Remote-reader retirement handshake: destination publishes mig_seq
                # on its forward stream after prior GEMMs retire; source acquires
                # before issuing direct SDMA writes into destination's live slot.
                if dst_rank == fx.Int32(rank):
                    comm_ops.fence_system_release()
                    comm_ops.store_i64_global_system_monotonic(
                        p_ack[fx.Int32(rank)], mig_seq
                    )

                if src_rank == fx.Int32(rank):
                    dst_ack_ptr = p_ack[dst_rank]
                    seen_ack = fx.Int64(comm_ops.load_i64_acquire(dst_ack_ptr))
                    while seen_ack < mig_seq:
                        rocdl.s_sleep(1)
                        seen_ack = fx.Int64(comm_ops.load_i64_acquire(dst_ack_ptr))
                    comm_ops.fence_system_acquire()
                    pptrs = ptr_buf_tensor(arg_peer_layer_ptrs, fx.Int64)
                    pstrides = ptr_buf_tensor(arg_peer_layer_strides, fx.Int64)
                    src_base = (cur_layer * fx.Int32(ws) + src_rank) * fx.Int32(4)
                    dst_base = (cur_layer * fx.Int32(ws) + dst_rank) * fx.Int32(4)
                    if (pptrs[src_base] != fx.Int64(0)) & (
                        pptrs[dst_base] != fx.Int64(0)
                    ):
                        comm_ops.fence_system_release()
                        sdma = cco.DevComm(dev_comm).sdma()
                        for k in range_constexpr(4):
                            src_va = (
                                pptrs[src_base + fx.Int32(k)]
                                + fx.Int64(src_slot) * pstrides[src_base + fx.Int32(k)]
                            )
                            dst_va = (
                                pptrs[dst_base + fx.Int32(k)]
                                + fx.Int64(victim_slot)
                                * pstrides[dst_base + fx.Int32(k)]
                            )
                            if const_expr(k < 3):
                                sdma.put_ptr(
                                    dst_rank,
                                    dst_va,
                                    src_va,
                                    fx.Int64(region_sizes[k]),
                                    fx.Int32(queue_id),
                                    coop=cco.CoopScope.THREAD,
                                    local_signal=False,
                                    remote_signal=False,
                                    aggregate=True,
                                )
                            else:
                                sdma.put_ptr(
                                    dst_rank,
                                    dst_va,
                                    src_va,
                                    fx.Int64(region_sizes[k]),
                                    fx.Int32(queue_id),
                                    coop=cco.CoopScope.THREAD,
                                    local_signal=True,
                                    remote_signal=True,
                                    aggregate=True,
                                )
                        sdma.commit(
                            dst_rank, fx.Int32(queue_id), coop=cco.CoopScope.THREAD
                        )
                ms[fx.Int32(MIG_F_STATE)] = fx.Int32(MIG_COPYING)
            t1 = memrealtime()
            dt = t1 - t0
            tel[fx.Int32(TEL_SUBMIT_CALLS)] = tel[
                fx.Int32(TEL_SUBMIT_CALLS)
            ] + fx.Int64(1)
            tel[fx.Int32(TEL_SUBMIT_TICKS)] = tel[fx.Int32(TEL_SUBMIT_TICKS)] + dt
            if did_active != fx.Int32(0):
                tel[fx.Int32(TEL_SUBMIT_ACTIVE)] = tel[
                    fx.Int32(TEL_SUBMIT_ACTIVE)
                ] + fx.Int64(1)
                tel[fx.Int32(TEL_SUBMIT_ACTIVE_TICKS)] = (
                    tel[fx.Int32(TEL_SUBMIT_ACTIVE_TICKS)] + dt
                )

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_peer_layer_ptrs: fx.Int64,
        arg_peer_layer_strides: fx.Int64,
        arg_p2p_drain_ack: fx.Int64,
        arg_telemetry: fx.Int64,
        expected_layer_id: fx.Int32,
        stream: fx.Stream,
    ):
        _submit_direct(
            dev_comm,
            arg_mig_state,
            arg_peer_layer_ptrs,
            arg_peer_layer_strides,
            arg_p2p_drain_ack,
            arg_telemetry,
            expected_layer_id,
        ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


@functools.cache
def _build_commit_direct_kernel(
    rank: int,
    world_size: int,
    epr: int,
    queue_id: int,
):
    """1-WG non-staging commit kernel: wait/quiet SDMA, acquire system fence, publish route_state."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr
    import mori.cco.device.flydsl as cco

    ws = int(world_size)

    @flyc.kernel(
        name=f"eplb_mig_commit_direct_r{rank}_w{ws}_e{int(epr)}_q{queue_id}_v2",
        known_block_size=[64, 1, 1],
    )
    def _commit_direct(
        dev_comm: fx.Int64,
        arg_route_state: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_sig_counts: fx.Int64,
        arg_telemetry: fx.Int64,
        expected_layer_id: fx.Int32,
        force_commit: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        if tid == fx.Int32(0):
            t0 = memrealtime()
            tel = ptr_buf_tensor(arg_telemetry, fx.Int64)
            ms = ptr_buf_tensor(arg_mig_state, fx.Int32)
            st = ptr_buf_tensor(arg_route_state, fx.Int32)
            state = ms[fx.Int32(MIG_F_STATE)]
            cur_layer = ms[fx.Int32(MIG_F_LAYER_ID)]
            step_cnt = st[fx.Int32(7)]
            commit_step = ms[fx.Int32(MIG_F_COMMIT_STEP)]

            layer_match = (expected_layer_id < fx.Int32(0)) | (
                cur_layer == expected_layer_id
            )
            step_ok = (force_commit != fx.Int32(0)) | (step_cnt >= commit_step)
            ready = (state == fx.Int32(MIG_COPYING)) & layer_match & step_ok

            if ready:
                src_rank = ms[fx.Int32(MIG_F_SRC_RANK)]
                dst_rank = ms[fx.Int32(MIG_F_DST_RANK)]
                victim_slot = ms[fx.Int32(MIG_F_VICTIM_SLOT)]
                sdma = cco.DevComm(dev_comm).sdma()
                if src_rank == fx.Int32(rank):
                    sdma.quiet_queue(dst_rank, fx.Int32(queue_id))
                if dst_rank == fx.Int32(rank):
                    sig_t = ptr_buf_tensor(arg_sig_counts, fx.Int64)
                    sig_expected = sig_t[src_rank * fx.Int32(ws) + dst_rank]
                    sdma.wait_signal(src_rank, fx.Int32(queue_id), sig_expected)
                    comm_ops.fence_system_acquire()

                e_log = st[fx.Int32(0)]
                max_rep = st[fx.Int32(1)]
                lut_off = st[fx.Int32(2)]
                l2p_off = st[fx.Int32(3)]
                rcnt_off = st[fx.Int32(4)]
                ema_off = st[fx.Int32(5)]
                multi_off = ema_off + e_log
                hot_logical = ms[fx.Int32(MIG_F_HOT_LOGICAL)]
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
                ms[fx.Int32(MIG_F_STATE)] = fx.Int32(MIG_IDLE)
                t1 = memrealtime()
                tel[fx.Int32(TEL_COMMIT_CALLS)] = tel[
                    fx.Int32(TEL_COMMIT_CALLS)
                ] + fx.Int64(1)
                tel[fx.Int32(TEL_COMMIT_ACTIVE)] = tel[
                    fx.Int32(TEL_COMMIT_ACTIVE)
                ] + fx.Int64(1)
                tel[fx.Int32(TEL_COMMIT_WAIT_TICKS)] = tel[
                    fx.Int32(TEL_COMMIT_WAIT_TICKS)
                ] + (t1 - t0)
            else:
                t1 = memrealtime()
                tel[fx.Int32(TEL_COMMIT_CALLS)] = tel[
                    fx.Int32(TEL_COMMIT_CALLS)
                ] + fx.Int64(1)
                tel[fx.Int32(TEL_COMMIT_NOOP_TICKS)] = tel[
                    fx.Int32(TEL_COMMIT_NOOP_TICKS)
                ] + (t1 - t0)

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        arg_route_state: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_sig_counts: fx.Int64,
        arg_telemetry: fx.Int64,
        expected_layer_id: fx.Int32,
        force_commit: fx.Int32,
        stream: fx.Stream,
    ):
        _commit_direct(
            dev_comm,
            arg_route_state,
            arg_mig_state,
            arg_sig_counts,
            arg_telemetry,
            expected_layer_id,
            force_commit,
        ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


@functools.cache
def _build_fused_lplb_eplb_direct_kernel(
    rank: int,
    world_size: int,
    epr: int,
    queue_id: int,
    region_sizes: tuple[int, int, int, int],
    phys_cnt_stride: int,
    slot_direct: bool,
):
    """Single-launch 1-WG fused GPU kernel: LPLB + zero-staging direct HIP IPC Async SDMA EPLB.

    Grid: ``(1, 1, 1)``, Block: ``(256, 1, 1)`` — zero staging VRAM, zero HBM copy,
    zero cross-WG atomic handshake.

    Race-free 1-step quiesce-before-submit protocol:
      - Step t: Phase 3 removes victim_pid from route_state (IDLE -> QUIESCED). No SDMA yet.
      - Step t+1: MoE runs with 0 tokens routed to victim_pid. Phase 1 waits for every peer's
        epoch-tagged phys_cnt[t+1] (proving dst_rank retired step t's GEMM on victim_slot),
        then Phase 4 issues direct non-staging SDMA straight into dst_rank's live victim_slot
        (QUIESCED -> COPYING, commit_step = step_after + commit_delay).
      - Step t+1+commit_delay: Phase 2 waits SDMA signal, acquires system fence, and publishes
        victim_pid into route_state (COPYING -> IDLE) in ~8.6 us.
    """
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import const_expr, range_constexpr, rocdl
    from flydsl.expr.typing import T
    import mori.cco.device.flydsl as cco
    from ._vendor.waveops import _wave_inclusive_scan_i32

    ws = int(world_size)
    wg_size = 256
    num_waves = 4

    lanes_per_rank = 64
    while lanes_per_rank > 1 and (ws * lanes_per_rank > wg_size):
        lanes_per_rank //= 2
    cols_per_lane = wg_size // lanes_per_rank
    red_dists = tuple(1 << b for b in range(lanes_per_rank.bit_length() - 2, -1, -1))

    rloads_bytes = ws * wg_size * 8
    final_rloads_off = rloads_bytes
    hot_red_off = final_rloads_off + ws * 8
    vic_red_off = hot_red_off + num_waves * 16
    multi_cnt_off = vic_red_off + num_waves * 20
    elect_lds_bytes = ((multi_cnt_off + num_waves * 4 + 15) // 16) * 16
    total_lds_bytes = max(8192 * 4, elect_lds_bytes)

    @fx.struct
    class FusedDirectLds:
        buf: fx.Array[fx.Int8, total_lds_bytes, 16]

    def _lds_load_i64(byte_addr_i32):
        ptr = fx.inttoptr(
            fx.PointerType.get(T.i64, fx.AddressSpace.Shared, 8),
            fx.Int32(byte_addr_i32),
        )
        return fx.Int64(fx.ptr_load(ptr))

    def _lds_store_i64(byte_addr_i32, val_i64):
        ptr = fx.inttoptr(
            fx.PointerType.get(T.i64, fx.AddressSpace.Shared, 8),
            fx.Int32(byte_addr_i32),
        )
        fx.ptr_store(fx.Int64(val_i64), ptr)

    def _lds_load_i32(byte_addr_i32):
        ptr = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4),
            fx.Int32(byte_addr_i32),
        )
        return fx.Int32(fx.ptr_load(ptr))

    def _lds_store_i32(byte_addr_i32, val_i32):
        ptr = fx.inttoptr(
            fx.PointerType.get(T.i32, fx.AddressSpace.Shared, 4),
            fx.Int32(byte_addr_i32),
        )
        fx.ptr_store(fx.Int32(val_i32), ptr)

    def _bperm_i32(val_i32, src_lane_i32):
        return fx.Int32(rocdl.ds_bpermute(T.i32, src_lane_i32 * fx.Int32(4), val_i32))

    def _bperm_i64(val_i64, src_lane_i32):
        lo = fx.Int32(val_i64 & fx.Int64(0xFFFFFFFF))
        hi = fx.Int32((val_i64 >> fx.Int64(32)) & fx.Int64(0xFFFFFFFF))
        p_lo = _bperm_i32(lo, src_lane_i32)
        p_hi = _bperm_i32(hi, src_lane_i32)
        return (fx.Int64(p_hi) << fx.Int64(32)) | (
            fx.Int64(p_lo) & fx.Int64(0xFFFFFFFF)
        )

    @flyc.kernel(
        name=(
            f"mega_moe_fused_direct_lplb_eplb_r{rank}_w{ws}_e{int(epr)}_q{queue_id}_o1"
            f"_ps{int(phys_cnt_stride)}_d{int(slot_direct)}_v5"
        ),
        known_block_size=[wg_size, 1, 1],
    )
    def _fused_direct(
        dev_comm: fx.Int64,
        arg_route_state: fx.Int64,
        arg_p2p_phys: fx.Int64,
        arg_expected: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_layer_mig_state: fx.Int64,
        arg_layer_mig_sig: fx.Int64,
        arg_inflight_state: fx.Int64,
        arg_sig_counts: fx.Int64,
        arg_layer_gate: fx.Int64,
        arg_policy_cfg: fx.Int64,
        arg_peer_layer_ptrs: fx.Int64,
        arg_peer_layer_strides: fx.Int64,
        arg_p2p_drain_ack: fx.Int64,
        arg_dp_ptrs: fx.Int64,
        arg_telemetry: fx.Int64,
        layer_id: fx.Int32,
        arg_algo_override: fx.Int32,
        arg_sbm_q4_override: fx.Int32,
        arg_num_passes: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid & fx.Int32(63)
        wave_id = tid >> fx.Int32(6)
        lds = fx.SharedAllocator().allocate(FusedDirectLds).peek()
        lds_work_i32 = fx.Int32(fx.ptrtoint(lds.buf.ptr))
        lds_work_i64 = fx.Int64(fx.ptrtoint(lds.buf.ptr))

        st = ptr_buf_tensor(arg_route_state, fx.Int32)
        ms = ptr_buf_tensor(arg_mig_state, fx.Int32)
        lms = ptr_buf_tensor(arg_layer_mig_state, fx.Int32)
        lsig = ptr_buf_tensor(arg_layer_mig_sig, fx.Int64)
        infl = ptr_buf_tensor(arg_inflight_state, fx.Int32)
        lms_off = layer_id * fx.Int32(MIG_STATE_WORDS)
        tel = ptr_buf_tensor(arg_telemetry, fx.Int64)

        algo_pre = (arg_algo_override >= fx.Int32(0)).select(
            arg_algo_override, st[fx.Int32(8)]
        )
        umask_pre = st[fx.Int32(9)]
        step_before = st[fx.Int32(7)]
        is_active = algo_pre != fx.Int32(LPLB_ALGO_OFF)
        did_lplb_update = is_active & ((step_before & umask_pre) == fx.Int32(0))
        fx.barrier()

        # ---- Phase 1: LPLB route_state_update (epoch-tagged phys_cnt acquire wait) ----
        fast_eplb_update_device(
            tid,
            lds_work_i64,
            arg_route_state,
            npes=ws,
            epr=epr,
            arg_p2p_phys=arg_p2p_phys,
            arg_expected=arg_expected,
            phys_cnt_stride=phys_cnt_stride,
            num_slots=ROUTE_LUT_SLOTS,
            pb=wg_size,
            slot_direct=slot_direct,
            arg_algo_override=arg_algo_override,
            arg_sbm_q4_override=arg_sbm_q4_override,
            arg_num_passes=arg_num_passes,
        )
        fx.barrier()

        l_state = lms[lms_off + fx.Int32(MIG_F_STATE)]
        l_commit_step = lms[lms_off + fx.Int32(MIG_F_COMMIT_STEP)]
        step_after = st[fx.Int32(7)]
        commit_ready = (l_state == fx.Int32(MIG_COPYING)) & (
            step_after >= l_commit_step
        )
        submit_ready = l_state == fx.Int32(MIG_QUIESCED)

        if commit_ready:
            # ---- Phase 2: Per-Layer 1-WG Non-Staging Commit (exact FIFO signal wait + publish) ----
            if tid == fx.Int32(0):
                t0_c = memrealtime()
                src_rank = lms[lms_off + fx.Int32(MIG_F_SRC_RANK)]
                dst_rank = lms[lms_off + fx.Int32(MIG_F_DST_RANK)]
                victim_slot = lms[lms_off + fx.Int32(MIG_F_VICTIM_SLOT)]
                sdma = cco.DevComm(dev_comm).sdma()
                if src_rank == fx.Int32(rank):
                    sdma.quiet_queue(dst_rank, fx.Int32(queue_id))
                if dst_rank == fx.Int32(rank):
                    sig_expected = lsig[layer_id]
                    sdma.wait_signal(src_rank, fx.Int32(queue_id), sig_expected)
                    comm_ops.fence_system_acquire()

                e_log_p = st[fx.Int32(0)]
                max_rep_p = st[fx.Int32(1)]
                lut_off_p = st[fx.Int32(2)]
                l2p_off_p = st[fx.Int32(3)]
                rcnt_off_p = st[fx.Int32(4)]
                ema_off_p = st[fx.Int32(5)]
                multi_off_p = ema_off_p + e_log_p
                hot_logical_p = lms[lms_off + fx.Int32(MIG_F_HOT_LOGICAL)]
                victim_pid_p = dst_rank * fx.Int32(epr) + victim_slot
                rc_h_p = st[rcnt_off_p + hot_logical_p]
                if rc_h_p < max_rep_p:
                    h_l2p_p = l2p_off_p + hot_logical_p * max_rep_p
                    st[h_l2p_p + rc_h_p] = victim_pid_p
                    new_rc_p = rc_h_p + fx.Int32(1)
                    st[rcnt_off_p + hot_logical_p] = new_rc_p
                    h_lut_p = lut_off_p + hot_logical_p * fx.Int32(ROUTE_LUT_SLOTS)
                    for s in range_constexpr(ROUTE_LUT_SLOTS):
                        rep_idx = (fx.Int32(s) * new_rc_p) // fx.Int32(ROUTE_LUT_SLOTS)
                        st[h_lut_p + fx.Int32(s)] = st[h_l2p_p + rep_idx]
                    if rc_h_p == fx.Int32(1):
                        n_multi_p = st[fx.Int32(6)]
                        st[multi_off_p + n_multi_p] = hot_logical_p
                        st[fx.Int32(6)] = n_multi_p + fx.Int32(1)
                lms[lms_off + fx.Int32(MIG_F_STATE)] = fx.Int32(MIG_IDLE)
                cur_inf = infl[fx.Int32(0)]
                new_inf = (cur_inf > fx.Int32(0)).select(
                    cur_inf - fx.Int32(1), fx.Int32(0)
                )
                infl[fx.Int32(0)] = new_inf
                ms[fx.Int32(MIG_F_STATE)] = (new_inf > fx.Int32(0)).select(
                    fx.Int32(MIG_COPYING), fx.Int32(MIG_IDLE)
                )
                t1_c = memrealtime()
                tel[fx.Int32(TEL_COMMIT_CALLS)] = tel[
                    fx.Int32(TEL_COMMIT_CALLS)
                ] + fx.Int64(1)
                tel[fx.Int32(TEL_COMMIT_ACTIVE)] = tel[
                    fx.Int32(TEL_COMMIT_ACTIVE)
                ] + fx.Int64(1)
                tel[fx.Int32(TEL_COMMIT_WAIT_TICKS)] = tel[
                    fx.Int32(TEL_COMMIT_WAIT_TICKS)
                ] + (t1_c - t0_c)
        elif submit_ready:
            # ---- Phase 3 (fallback): Direct Non-Staging SDMA Submit from external QUIESCED ----
            if tid == fx.Int32(0):
                t0_s = memrealtime()
                cfg = ptr_buf_tensor(arg_policy_cfg, fx.Int32)
                commit_delay = cfg[fx.Int32(CFG_COMMIT_DELAY)]
                src_rank = lms[lms_off + fx.Int32(MIG_F_SRC_RANK)]
                src_slot = lms[lms_off + fx.Int32(MIG_F_SRC_SLOT)]
                dst_rank = lms[lms_off + fx.Int32(MIG_F_DST_RANK)]
                victim_slot = lms[lms_off + fx.Int32(MIG_F_VICTIM_SLOT)]
                mig_seq = fx.Int64(lms[lms_off + fx.Int32(MIG_F_SEQ)])
                p_ack = ptr_buf_tensor(arg_p2p_drain_ack, fx.Int64)

                if dst_rank == fx.Int32(rank):
                    comm_ops.fence_system_release()
                    comm_ops.store_i64_global_system_monotonic(
                        p_ack[fx.Int32(rank)], mig_seq
                    )

                if src_rank == fx.Int32(rank):
                    dst_ack_ptr = p_ack[dst_rank]
                    seen_ack = fx.Int64(comm_ops.load_i64_acquire(dst_ack_ptr))
                    while seen_ack < mig_seq:
                        rocdl.s_sleep(1)
                        seen_ack = fx.Int64(comm_ops.load_i64_acquire(dst_ack_ptr))
                    comm_ops.fence_system_acquire()
                    pptrs = ptr_buf_tensor(arg_peer_layer_ptrs, fx.Int64)
                    pstrides = ptr_buf_tensor(arg_peer_layer_strides, fx.Int64)
                    src_base = (layer_id * fx.Int32(ws) + src_rank) * fx.Int32(4)
                    dst_base = (layer_id * fx.Int32(ws) + dst_rank) * fx.Int32(4)
                    if (pptrs[src_base] != fx.Int64(0)) & (
                        pptrs[dst_base] != fx.Int64(0)
                    ):
                        comm_ops.fence_system_release()
                        sdma = cco.DevComm(dev_comm).sdma()
                        for k in range_constexpr(4):
                            src_va = (
                                pptrs[src_base + fx.Int32(k)]
                                + fx.Int64(src_slot) * pstrides[src_base + fx.Int32(k)]
                            )
                            dst_va = (
                                pptrs[dst_base + fx.Int32(k)]
                                + fx.Int64(victim_slot)
                                * pstrides[dst_base + fx.Int32(k)]
                            )
                            if const_expr(k < 3):
                                sdma.put_ptr(
                                    dst_rank,
                                    dst_va,
                                    src_va,
                                    fx.Int64(region_sizes[k]),
                                    fx.Int32(queue_id),
                                    coop=cco.CoopScope.THREAD,
                                    local_signal=False,
                                    remote_signal=False,
                                    aggregate=True,
                                )
                            else:
                                sdma.put_ptr(
                                    dst_rank,
                                    dst_va,
                                    src_va,
                                    fx.Int64(region_sizes[k]),
                                    fx.Int32(queue_id),
                                    coop=cco.CoopScope.THREAD,
                                    local_signal=True,
                                    remote_signal=True,
                                    aggregate=True,
                                )
                        sdma.commit(
                            dst_rank, fx.Int32(queue_id), coop=cco.CoopScope.THREAD
                        )

                lms[lms_off + fx.Int32(MIG_F_COMMIT_STEP)] = step_after + commit_delay
                lms[lms_off + fx.Int32(MIG_F_STATE)] = fx.Int32(MIG_COPYING)
                t1_s = memrealtime()
                dt_s = t1_s - t0_s
                tel[fx.Int32(TEL_SUBMIT_CALLS)] = tel[
                    fx.Int32(TEL_SUBMIT_CALLS)
                ] + fx.Int64(1)
                tel[fx.Int32(TEL_SUBMIT_TICKS)] = tel[fx.Int32(TEL_SUBMIT_TICKS)] + dt_s
                tel[fx.Int32(TEL_SUBMIT_ACTIVE)] = tel[
                    fx.Int32(TEL_SUBMIT_ACTIVE)
                ] + fx.Int64(1)
                tel[fx.Int32(TEL_SUBMIT_ACTIVE_TICKS)] = (
                    tel[fx.Int32(TEL_SUBMIT_ACTIVE_TICKS)] + dt_s
                )
        else:
            # ---- Phase 3: Elect & Quiesce (IDLE -> QUIESCED; SDMA fires on next step!) ----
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

            if (
                did_lplb_update
                & (l_state == fx.Int32(MIG_IDLE))
                & (cur_inflight < max_inflight)
                & (elect_interval >= fx.Int32(1))
                & ((step_before % elect_interval) == fx.Int32(0))
            ):
                lg = ptr_buf_tensor(arg_layer_gate, fx.Int32)
                lg_base = layer_id * fx.Int32(2)
                cd_until = lg[lg_base + fx.Int32(1)]
                in_cooldown = step_after < cd_until
                if in_cooldown & (min_skew_streak >= fx.Int32(1)):
                    if tid == fx.Int32(0):
                        lg[lg_base] = fx.Int32(0)
                        ms[fx.Int32(MIG_F_SKEW_STREAK)] = fx.Int32(0)
                else:
                    e_log = st[fx.Int32(0)]
                    max_rep = st[fx.Int32(1)]
                    lut_off = st[fx.Int32(2)]
                    l2p_off = st[fx.Int32(3)]
                    rcnt_off = st[fx.Int32(4)]
                    ema_off = st[fx.Int32(5)]
                    multi_off = ema_off + e_log

                    is_decode = algo_pre == fx.Int32(LPLB_ALGO_DECODE)
                    eff_sbm_q4 = (arg_sbm_q4_override > fx.Int32(0)).select(
                        arg_sbm_q4_override, st[fx.Int32(12)]
                    )
                    for r in range_constexpr(ws):
                        _lds_store_i64(
                            lds_work_i32
                            + (fx.Int32(r) * fx.Int32(wg_size) + tid) * fx.Int32(8),
                            fx.Int64(0),
                        )
                    fx.barrier()

                    my_raw_ema = fx.Int64(0)
                    for e in range(tid, e_log, fx.Int32(wg_size)):
                        e = fx.Int32(e)
                        em = st[ema_off + e]
                        rc = st[rcnt_off + e]
                        if (em > fx.Int32(0)) & (rc > fx.Int32(0)):
                            my_raw_ema = my_raw_ema + fx.Int64(em)
                            if is_decode:
                                p_prim = st[lut_off + e * fx.Int32(ROUTE_LUT_SLOTS)]
                                if p_prim >= fx.Int32(0):
                                    owner = p_prim // fx.Int32(epr)
                                    addr = lds_work_i32 + (
                                        owner * fx.Int32(wg_size) + tid
                                    ) * fx.Int32(8)
                                    _lds_store_i64(
                                        addr,
                                        _lds_load_i64(addr)
                                        + fx.Int64(eff_sbm_q4)
                                        + fx.Int64(em),
                                    )
                            else:
                                per_rep = fx.Int64(em // rc)
                                base = l2p_off + e * max_rep
                                for j in range(fx.Int32(0), rc, fx.Int32(1)):
                                    j = fx.Int32(j)
                                    pid = st[base + j]
                                    owner = pid // fx.Int32(epr)
                                    addr = lds_work_i32 + (
                                        owner * fx.Int32(wg_size) + tid
                                    ) * fx.Int32(8)
                                    _lds_store_i64(addr, _lds_load_i64(addr) + per_rep)
                    fx.barrier()

                    for d_raw in range_constexpr(6):
                        my_raw_ema = my_raw_ema + _bperm_i64(
                            my_raw_ema, lane ^ fx.Int32(1 << (5 - d_raw))
                        )
                    if lane == fx.Int32(0):
                        _lds_store_i64(
                            lds_work_i32
                            + fx.Int32(hot_red_off)
                            + wave_id * fx.Int32(8),
                            my_raw_ema,
                        )
                    if tid < fx.Int32(ws * lanes_per_rank):
                        my_r = tid // fx.Int32(lanes_per_rank)
                        my_l = tid - my_r * fx.Int32(lanes_per_rank)
                        acc = fx.Int64(0)
                        c_start = my_l * fx.Int32(cols_per_lane)
                        for c_off in range_constexpr(cols_per_lane):
                            acc = acc + _lds_load_i64(
                                lds_work_i32
                                + (my_r * fx.Int32(wg_size) + c_start + fx.Int32(c_off))
                                * fx.Int32(8)
                            )
                        for dist in range_constexpr(len(red_dists)):
                            d = red_dists[dist]
                            acc = acc + _bperm_i64(acc, lane ^ fx.Int32(d))
                        if my_l == fx.Int32(0):
                            _lds_store_i64(
                                lds_work_i32
                                + fx.Int32(final_rloads_off)
                                + my_r * fx.Int32(8),
                                acc,
                            )
                    fx.barrier()

                    total_raw_ema = fx.Int64(0)
                    for w in range_constexpr(num_waves):
                        total_raw_ema = total_raw_ema + _lds_load_i64(
                            lds_work_i32 + fx.Int32(hot_red_off + w * 8)
                        )
                    total_ema = fx.Int64(0)
                    max_rl = fx.Int64(-1)
                    min_rl = fx.Int64(0x7FFFFFFFFFFFFFFF)
                    max_r = fx.Int32(-1)
                    for r in range_constexpr(ws):
                        rl = _lds_load_i64(
                            lds_work_i32 + fx.Int32(final_rloads_off + r * 8)
                        )
                        total_ema = total_ema + rl
                        if rl > max_rl:
                            max_rl = rl
                            max_r = fx.Int32(r)
                        if rl < min_rl:
                            min_rl = rl

                    ema_ok = total_raw_ema >= fx.Int64(min_total_ema)
                    skew_ok = (
                        (max_rl >= fx.Int64(0))
                        & (total_ema > fx.Int64(0))
                        & (
                            max_rl * fx.Int64(ws) * fx.Int64(skew_den)
                            >= total_ema * fx.Int64(skew_num)
                        )
                    )
                    if tid == fx.Int32(0):
                        prev_streak = lg[lg_base]
                        upd_streak = (ema_ok & skew_ok).select(
                            prev_streak + fx.Int32(1), fx.Int32(0)
                        )
                        lg[lg_base] = upd_streak
                        ms[fx.Int32(MIG_F_SKEW_STREAK)] = upd_streak
                        _lds_store_i32(lds_work_i32 + fx.Int32(hot_red_off), upd_streak)
                    fx.barrier()
                    new_streak = _lds_load_i32(lds_work_i32 + fx.Int32(hot_red_off))

                    gates_ok = (
                        ema_ok
                        & skew_ok
                        & (new_streak >= min_skew_streak)
                        & (max_r >= fx.Int32(0))
                    )
                    if gates_ok:
                        hot_e = fx.Int32(-1)
                        hot_em = fx.Int32(0)
                        hot_rc = fx.Int32(1)
                        src_pid_best = fx.Int32(-1)
                        for e in range(tid, e_log, fx.Int32(wg_size)):
                            e = fx.Int32(e)
                            rc = st[rcnt_off + e]
                            em = st[ema_off + e]
                            if (rc > fx.Int32(0)) & (rc < max_rep) & (em > fx.Int32(0)):
                                base = l2p_off + e * max_rep
                                on_max = fx.Int32(0)
                                cand_src = fx.Int32(-1)
                                if is_decode:
                                    p_prim = st[lut_off + e * fx.Int32(ROUTE_LUT_SLOTS)]
                                    if (
                                        (p_prim >= fx.Int32(0))
                                        & ((p_prim // fx.Int32(epr)) == max_r)
                                        & (
                                            fx.Int64(eff_sbm_q4) + fx.Int64(em)
                                            < (max_rl - min_rl)
                                        )
                                    ):
                                        on_max = fx.Int32(1)
                                        cand_src = p_prim
                                else:
                                    for j in range(fx.Int32(0), rc, fx.Int32(1)):
                                        j = fx.Int32(j)
                                        pid = st[base + j]
                                        if (pid // fx.Int32(epr)) == max_r:
                                            on_max = fx.Int32(1)
                                            if cand_src < fx.Int32(0):
                                                cand_src = pid
                                if on_max != fx.Int32(0):
                                    better = hot_e < fx.Int32(0)
                                    if not better:
                                        lhs = fx.Int64(em) * fx.Int64(
                                            is_decode.select(fx.Int32(1), hot_rc)
                                        )
                                        rhs = fx.Int64(hot_em) * fx.Int64(
                                            is_decode.select(fx.Int32(1), rc)
                                        )
                                        better = (lhs > rhs) | (
                                            (lhs == rhs) & (e < hot_e)
                                        )
                                    if better:
                                        hot_e = e
                                        hot_em = em
                                        hot_rc = rc
                                        src_pid_best = cand_src

                        for d in range_constexpr(6):
                            partner = lane ^ fx.Int32(1 << (5 - d))
                            o_e = _bperm_i32(hot_e, partner)
                            o_em = _bperm_i32(hot_em, partner)
                            o_rc = _bperm_i32(hot_rc, partner)
                            o_src = _bperm_i32(src_pid_best, partner)
                            take = fx.Int32(0)
                            if o_e >= fx.Int32(0):
                                if hot_e < fx.Int32(0):
                                    take = fx.Int32(1)
                                else:
                                    lhs = fx.Int64(o_em) * fx.Int64(
                                        is_decode.select(fx.Int32(1), hot_rc)
                                    )
                                    rhs = fx.Int64(hot_em) * fx.Int64(
                                        is_decode.select(fx.Int32(1), o_rc)
                                    )
                                    if (lhs > rhs) | ((lhs == rhs) & (o_e < hot_e)):
                                        take = fx.Int32(1)
                            if take != fx.Int32(0):
                                hot_e = o_e
                                hot_em = o_em
                                hot_rc = o_rc
                                src_pid_best = o_src

                        if lane == fx.Int32(0):
                            w_base = (
                                lds_work_i32
                                + fx.Int32(hot_red_off)
                                + wave_id * fx.Int32(16)
                            )
                            _lds_store_i32(w_base, hot_e)
                            _lds_store_i32(w_base + fx.Int32(4), hot_em)
                            _lds_store_i32(w_base + fx.Int32(8), hot_rc)
                            _lds_store_i32(w_base + fx.Int32(12), src_pid_best)
                        fx.barrier()

                        hot_e = fx.Int32(-1)
                        hot_em = fx.Int32(0)
                        hot_rc = fx.Int32(1)
                        src_pid_best = fx.Int32(-1)
                        for w in range_constexpr(num_waves):
                            w_base = lds_work_i32 + fx.Int32(hot_red_off + w * 16)
                            o_e = _lds_load_i32(w_base)
                            o_em = _lds_load_i32(w_base + fx.Int32(4))
                            o_rc = _lds_load_i32(w_base + fx.Int32(8))
                            o_src = _lds_load_i32(w_base + fx.Int32(12))
                            if o_e >= fx.Int32(0):
                                take = hot_e < fx.Int32(0)
                                if not take:
                                    lhs = fx.Int64(o_em) * fx.Int64(
                                        is_decode.select(fx.Int32(1), hot_rc)
                                    )
                                    rhs = fx.Int64(hot_em) * fx.Int64(
                                        is_decode.select(fx.Int32(1), o_rc)
                                    )
                                    take = (lhs > rhs) | ((lhs == rhs) & (o_e < hot_e))
                                if take:
                                    hot_e = o_e
                                    hot_em = o_em
                                    hot_rc = o_rc
                                    src_pid_best = o_src

                        if hot_e >= fx.Int32(0):
                            hot_rank_mask = fx.Int32(0)
                            h_base = l2p_off + hot_e * max_rep
                            for j in range(fx.Int32(0), hot_rc, fx.Int32(1)):
                                j = fx.Int32(j)
                                hr = st[h_base + j] // fx.Int32(epr)
                                hot_rank_mask = hot_rank_mask | (fx.Int32(1) << hr)

                            vic_e = fx.Int32(-1)
                            vic_em = fx.Int32(0)
                            vic_rc = fx.Int32(2)
                            vic_pid = fx.Int32(-1)
                            vic_pos = fx.Int32(-1)
                            for e in range(tid, e_log, fx.Int32(wg_size)):
                                e = fx.Int32(e)
                                rc = st[rcnt_off + e]
                                if (e != hot_e) & (rc > fx.Int32(1)):
                                    em = st[ema_off + e]
                                    e_prim = st[lut_off + e * fx.Int32(ROUTE_LUT_SLOTS)]
                                    base = l2p_off + e * max_rep
                                    cand_pid = fx.Int32(-1)
                                    cand_pos = fx.Int32(-1)
                                    cand_inact = fx.Int32(0)
                                    cand_rl = fx.Int64(0x7FFFFFFFFFFFFFFF)
                                    for j in range(fx.Int32(0), rc, fx.Int32(1)):
                                        j = fx.Int32(j)
                                        pid = st[base + j]
                                        dr = pid // fx.Int32(epr)
                                        if (
                                            hot_rank_mask & (fx.Int32(1) << dr)
                                        ) == fx.Int32(0):
                                            dr_rl = _lds_load_i64(
                                                lds_work_i32
                                                + fx.Int32(final_rloads_off)
                                                + dr * fx.Int32(8)
                                            )
                                            p_inact = (
                                                is_decode & (pid != e_prim)
                                            ).select(fx.Int32(1), fx.Int32(0))
                                            if (dr_rl * fx.Int64(ws) <= total_ema) & (
                                                (cand_pid < fx.Int32(0))
                                                | (p_inact > cand_inact)
                                                | (
                                                    (p_inact == cand_inact)
                                                    & (
                                                        (dr_rl < cand_rl)
                                                        | (
                                                            (dr_rl == cand_rl)
                                                            & (pid < cand_pid)
                                                        )
                                                    )
                                                )
                                            ):
                                                cand_pid = pid
                                                cand_pos = j
                                                cand_inact = p_inact
                                                cand_rl = dr_rl
                                    if cand_pid >= fx.Int32(0):
                                        em = (cand_inact != fx.Int32(0)).select(
                                            fx.Int32(0), em
                                        )
                                        better = vic_e < fx.Int32(0)
                                        if not better:
                                            lhs = fx.Int64(em) * fx.Int64(
                                                vic_rc - fx.Int32(1)
                                            )
                                            rhs = fx.Int64(vic_em) * fx.Int64(
                                                rc - fx.Int32(1)
                                            )
                                            better = (lhs < rhs) | (
                                                (lhs == rhs) & (e < vic_e)
                                            )
                                        if better:
                                            vic_e = e
                                            vic_em = em
                                            vic_rc = rc
                                            vic_pid = cand_pid
                                            vic_pos = cand_pos

                            for d in range_constexpr(6):
                                partner = lane ^ fx.Int32(1 << (5 - d))
                                o_e = _bperm_i32(vic_e, partner)
                                o_em = _bperm_i32(vic_em, partner)
                                o_rc = _bperm_i32(vic_rc, partner)
                                o_pid = _bperm_i32(vic_pid, partner)
                                o_pos = _bperm_i32(vic_pos, partner)
                                take = fx.Int32(0)
                                if o_e >= fx.Int32(0):
                                    if vic_e < fx.Int32(0):
                                        take = fx.Int32(1)
                                    else:
                                        lhs = fx.Int64(o_em) * fx.Int64(
                                            vic_rc - fx.Int32(1)
                                        )
                                        rhs = fx.Int64(vic_em) * fx.Int64(
                                            o_rc - fx.Int32(1)
                                        )
                                        if (lhs < rhs) | ((lhs == rhs) & (o_e < vic_e)):
                                            take = fx.Int32(1)
                                if take != fx.Int32(0):
                                    vic_e = o_e
                                    vic_em = o_em
                                    vic_rc = o_rc
                                    vic_pid = o_pid
                                    vic_pos = o_pos

                            if lane == fx.Int32(0):
                                w_base = (
                                    lds_work_i32
                                    + fx.Int32(vic_red_off)
                                    + wave_id * fx.Int32(20)
                                )
                                _lds_store_i32(w_base, vic_e)
                                _lds_store_i32(w_base + fx.Int32(4), vic_em)
                                _lds_store_i32(w_base + fx.Int32(8), vic_rc)
                                _lds_store_i32(w_base + fx.Int32(12), vic_pid)
                                _lds_store_i32(w_base + fx.Int32(16), vic_pos)
                            fx.barrier()

                            vic_e = fx.Int32(-1)
                            vic_em = fx.Int32(0)
                            vic_rc = fx.Int32(2)
                            vic_pid = fx.Int32(-1)
                            vic_pos = fx.Int32(-1)
                            for w in range_constexpr(num_waves):
                                w_base = lds_work_i32 + fx.Int32(vic_red_off + w * 20)
                                o_e = _lds_load_i32(w_base)
                                o_em = _lds_load_i32(w_base + fx.Int32(4))
                                o_rc = _lds_load_i32(w_base + fx.Int32(8))
                                o_pid = _lds_load_i32(w_base + fx.Int32(12))
                                o_pos = _lds_load_i32(w_base + fx.Int32(16))
                                if o_e >= fx.Int32(0):
                                    take = vic_e < fx.Int32(0)
                                    if not take:
                                        lhs = fx.Int64(o_em) * fx.Int64(
                                            vic_rc - fx.Int32(1)
                                        )
                                        rhs = fx.Int64(vic_em) * fx.Int64(
                                            o_rc - fx.Int32(1)
                                        )
                                        take = (lhs < rhs) | (
                                            (lhs == rhs) & (o_e < vic_e)
                                        )
                                    if take:
                                        vic_e = o_e
                                        vic_em = o_em
                                        vic_rc = o_rc
                                        vic_pid = o_pid
                                        vic_pos = o_pos

                            pred_ok = fx.Int32(0)
                            hyst_ok = fx.Int32(0)
                            if (vic_e >= fx.Int32(0)) & (src_pid_best >= fx.Int32(0)):
                                dst_r_p = vic_pid // fx.Int32(epr)
                                dst_rl_p = _lds_load_i64(
                                    lds_work_i32
                                    + fx.Int32(final_rloads_off)
                                    + dst_r_p * fx.Int32(8)
                                )
                                ok_flag = fx.Int32(1)
                                v_l2p_chk = l2p_off + vic_e * max_rep
                                if is_decode:
                                    hot_cost_d = fx.Int64(eff_sbm_q4) + fx.Int64(hot_em)
                                    vic_cost_d = (vic_em > fx.Int32(0)).select(
                                        fx.Int64(eff_sbm_q4) + fx.Int64(vic_em),
                                        fx.Int64(0),
                                    )
                                    vic_prim_d = st[
                                        lut_off + vic_e * fx.Int32(ROUTE_LUT_SLOTS)
                                    ]
                                    vic_is_prim_d = vic_pid == vic_prim_d
                                    pred_dst_d = (
                                        dst_rl_p
                                        - vic_is_prim_d.select(vic_cost_d, fx.Int64(0))
                                        + hot_cost_d
                                    )
                                    if pred_dst_d >= max_rl:
                                        ok_flag = fx.Int32(0)
                                    if vic_is_prim_d & (vic_cost_d > fx.Int64(0)):
                                        fb_checked = fx.Int32(0)
                                        for j in range(
                                            fx.Int32(0), vic_rc, fx.Int32(1)
                                        ):
                                            j = fx.Int32(j)
                                            if (j != vic_pos) & (
                                                fb_checked == fx.Int32(0)
                                            ):
                                                p_rem = st[v_l2p_chk + j]
                                                if p_rem >= fx.Int32(0):
                                                    fb_checked = fx.Int32(1)
                                                    r_rem = p_rem // fx.Int32(epr)
                                                    rl_rem = _lds_load_i64(
                                                        lds_work_i32
                                                        + fx.Int32(final_rloads_off)
                                                        + r_rem * fx.Int32(8)
                                                    )
                                                    rem_after = (
                                                        rl_rem
                                                        + vic_cost_d
                                                        - (
                                                            (r_rem == max_r).select(
                                                                hot_cost_d, fx.Int64(0)
                                                            )
                                                        )
                                                    )
                                                    if rem_after >= max_rl:
                                                        ok_flag = fx.Int32(0)
                                    vic_disp_d = vic_is_prim_d.select(
                                        vic_cost_d, fx.Int64(0)
                                    )
                                    if hot_cost_d * fx.Int64(
                                        min_ratio_den
                                    ) >= vic_disp_d * fx.Int64(min_ratio_num):
                                        hyst_ok = fx.Int32(1)
                                else:
                                    hot_old_s = fx.Int64(hot_em) // fx.Int64(hot_rc)
                                    hot_new_s = fx.Int64(hot_em) // fx.Int64(
                                        hot_rc + fx.Int32(1)
                                    )
                                    vic_old_s = fx.Int64(vic_em) // fx.Int64(vic_rc)
                                    vic_new_s = fx.Int64(vic_em) // fx.Int64(
                                        vic_rc - fx.Int32(1)
                                    )
                                    vic_delta = vic_new_s - vic_old_s
                                    if dst_rl_p - vic_old_s + hot_new_s >= max_rl:
                                        ok_flag = fx.Int32(0)
                                    for j in range(fx.Int32(0), vic_rc, fx.Int32(1)):
                                        j = fx.Int32(j)
                                        if j != vic_pos:
                                            p_rem = st[v_l2p_chk + j]
                                            if p_rem >= fx.Int32(0):
                                                r_rem = p_rem // fx.Int32(epr)
                                                rl_rem = _lds_load_i64(
                                                    lds_work_i32
                                                    + fx.Int32(final_rloads_off)
                                                    + r_rem * fx.Int32(8)
                                                )
                                                if r_rem == max_r:
                                                    if (
                                                        rl_rem
                                                        - (hot_old_s - hot_new_s)
                                                        + vic_delta
                                                        >= max_rl
                                                    ):
                                                        ok_flag = fx.Int32(0)
                                                else:
                                                    if rl_rem + vic_delta >= max_rl:
                                                        ok_flag = fx.Int32(0)
                                    if fx.Int64(hot_em) * fx.Int64(
                                        vic_rc - fx.Int32(1)
                                    ) * fx.Int64(min_ratio_den) >= fx.Int64(
                                        vic_em
                                    ) * fx.Int64(
                                        hot_rc + fx.Int32(1)
                                    ) * fx.Int64(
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
                            if ratio_ok:
                                new_rc_v = vic_rc - fx.Int32(1)
                                n_multi = fx.Int32(0)
                                base_e = fx.Int32(0)
                                while base_e < e_log:
                                    e = base_e + tid
                                    is_m = fx.Int32(0)
                                    if e < e_log:
                                        rc_eff = (e == vic_e).select(
                                            new_rc_v, st[rcnt_off + e]
                                        )
                                        if rc_eff > fx.Int32(1):
                                            is_m = fx.Int32(1)
                                    incl = _wave_inclusive_scan_i32(is_m, lane)
                                    w_tot = _bperm_i32(incl, fx.Int32(63))
                                    w_off = fx.Int32(0)
                                    chunk_tot = w_tot
                                    if lane == fx.Int32(0):
                                        _lds_store_i32(
                                            lds_work_i32
                                            + fx.Int32(multi_cnt_off)
                                            + wave_id * fx.Int32(4),
                                            w_tot,
                                        )
                                    fx.barrier()
                                    chunk_tot = fx.Int32(0)
                                    for w in range_constexpr(num_waves):
                                        wc = _lds_load_i32(
                                            lds_work_i32
                                            + fx.Int32(multi_cnt_off + w * 4)
                                        )
                                        w_off = (fx.Int32(w) < wave_id).select(
                                            w_off + wc, w_off
                                        )
                                        chunk_tot = chunk_tot + wc
                                    fx.barrier()
                                    if is_m != fx.Int32(0):
                                        st[
                                            multi_off
                                            + n_multi
                                            + w_off
                                            + incl
                                            - fx.Int32(1)
                                        ] = e
                                    n_multi = n_multi + chunk_tot
                                    base_e = base_e + fx.Int32(wg_size)
                                fx.barrier()

                                if tid == fx.Int32(0):
                                    src_rank = src_pid_best // fx.Int32(epr)
                                    src_slot = src_pid_best - src_rank * fx.Int32(epr)
                                    dst_rank = vic_pid // fx.Int32(epr)
                                    victim_slot = vic_pid - dst_rank * fx.Int32(epr)
                                    v_l2p_base = l2p_off + vic_e * max_rep
                                    for j in range(vic_pos, new_rc_v, fx.Int32(1)):
                                        j = fx.Int32(j)
                                        st[v_l2p_base + j] = st[
                                            v_l2p_base + j + fx.Int32(1)
                                        ]
                                    st[v_l2p_base + new_rc_v] = fx.Int32(-1)
                                    st[rcnt_off + vic_e] = new_rc_v

                                    v_lut_base = lut_off + vic_e * fx.Int32(
                                        ROUTE_LUT_SLOTS
                                    )
                                    for s in range_constexpr(ROUTE_LUT_SLOTS):
                                        rep_idx = (fx.Int32(s) * new_rc_v) // fx.Int32(
                                            ROUTE_LUT_SLOTS
                                        )
                                        st[v_lut_base + fx.Int32(s)] = st[
                                            v_l2p_base + rep_idx
                                        ]

                                    dp_ptrs = ptr_buf_tensor(arg_dp_ptrs, fx.Int64)
                                    dp_va = dp_ptrs[layer_id]
                                    if dp_va != fx.Int64(0):
                                        dp = ptr_buf_tensor(dp_va, fx.Int32)
                                        if dp[vic_e] == vic_pid:
                                            dp[vic_e] = st[v_l2p_base]

                                    st[fx.Int32(6)] = n_multi

                                    sig_t = ptr_buf_tensor(arg_sig_counts, fx.Int64)
                                    pair_idx = src_rank * fx.Int32(ws) + dst_rank
                                    new_sig = sig_t[pair_idx] + fx.Int64(1)
                                    sig_t[pair_idx] = new_sig

                                    lsig[layer_id] = new_sig
                                    new_seq = ms[fx.Int32(MIG_F_SEQ)] + fx.Int32(1)
                                    ms[fx.Int32(MIG_F_SEQ)] = new_seq
                                    lms[lms_off + fx.Int32(MIG_F_SEQ)] = new_seq
                                    lms[lms_off + fx.Int32(MIG_F_LAYER_ID)] = layer_id
                                    lms[lms_off + fx.Int32(MIG_F_HOT_LOGICAL)] = hot_e
                                    lms[lms_off + fx.Int32(MIG_F_SRC_RANK)] = src_rank
                                    lms[lms_off + fx.Int32(MIG_F_SRC_SLOT)] = src_slot
                                    lms[lms_off + fx.Int32(MIG_F_DST_RANK)] = dst_rank
                                    lms[lms_off + fx.Int32(MIG_F_VICTIM_SLOT)] = (
                                        victim_slot
                                    )
                                    lms[lms_off + fx.Int32(MIG_F_COMMIT_STEP)] = (
                                        step_after + commit_delay
                                    )
                                    lms[lms_off + fx.Int32(MIG_F_SIG_EXPECTED)] = (
                                        fx.Int32(new_sig & fx.Int64(0xFFFFFFFF))
                                    )
                                    lms[lms_off + fx.Int32(MIG_F_STAGING_SLOT)] = (
                                        fx.Int32(0)
                                    )
                                    lms[lms_off + fx.Int32(MIG_F_VICTIM_LOGICAL)] = (
                                        vic_e
                                    )
                                    ms[fx.Int32(MIG_F_LAYER_ID)] = layer_id
                                    ms[fx.Int32(MIG_F_HOT_LOGICAL)] = hot_e
                                    ms[fx.Int32(MIG_F_SRC_RANK)] = src_rank
                                    ms[fx.Int32(MIG_F_SRC_SLOT)] = src_slot
                                    ms[fx.Int32(MIG_F_DST_RANK)] = dst_rank
                                    ms[fx.Int32(MIG_F_VICTIM_SLOT)] = victim_slot
                                    ms[fx.Int32(MIG_F_COMMIT_STEP)] = (
                                        step_after + commit_delay
                                    )
                                    ms[fx.Int32(MIG_F_SIG_EXPECTED)] = fx.Int32(
                                        new_sig & fx.Int64(0xFFFFFFFF)
                                    )
                                    ms[fx.Int32(MIG_F_VICTIM_LOGICAL)] = vic_e
                                    lg[lg_base] = fx.Int32(0)
                                    lg[lg_base + fx.Int32(1)] = (
                                        step_after + cooldown_steps
                                    )
                                    ms[fx.Int32(MIG_F_SKEW_STREAK)] = fx.Int32(0)
                                    ms[fx.Int32(MIG_F_COOLDOWN_UNTIL)] = (
                                        step_after + cooldown_steps
                                    )
                                    tel[fx.Int32(TEL_ELECTIONS_OK)] = tel[
                                        fx.Int32(TEL_ELECTIONS_OK)
                                    ] + fx.Int64(1)

                                    # Same-step drain_ack retirement handshake + immediate direct SDMA submit:
                                    # dst_rank has already finished this step's GEMM on its forward stream and
                                    # every rank has unrouted vic_pid before the next forward; src_rank acquires
                                    # dst_rank's mig_seq ack and launches direct SDMA immediately (eliminating
                                    # the fixed 1-step MIG_QUIESCED wait).
                                    t0_es = memrealtime()
                                    mig_seq_e = fx.Int64(new_seq)
                                    p_ack_e = ptr_buf_tensor(
                                        arg_p2p_drain_ack, fx.Int64
                                    )
                                    if dst_rank == fx.Int32(rank):
                                        comm_ops.fence_system_release()
                                        comm_ops.store_i64_global_system_monotonic(
                                            p_ack_e[fx.Int32(rank)], mig_seq_e
                                        )
                                    if src_rank == fx.Int32(rank):
                                        dst_ack_ptr_e = p_ack_e[dst_rank]
                                        seen_ack_e = fx.Int64(
                                            comm_ops.load_i64_acquire(dst_ack_ptr_e)
                                        )
                                        while seen_ack_e < mig_seq_e:
                                            rocdl.s_sleep(1)
                                            seen_ack_e = fx.Int64(
                                                comm_ops.load_i64_acquire(dst_ack_ptr_e)
                                            )
                                        comm_ops.fence_system_acquire()
                                        pptrs_e = ptr_buf_tensor(
                                            arg_peer_layer_ptrs, fx.Int64
                                        )
                                        pstrides_e = ptr_buf_tensor(
                                            arg_peer_layer_strides, fx.Int64
                                        )
                                        src_base_e = (
                                            layer_id * fx.Int32(ws) + src_rank
                                        ) * fx.Int32(4)
                                        dst_base_e = (
                                            layer_id * fx.Int32(ws) + dst_rank
                                        ) * fx.Int32(4)
                                        if (pptrs_e[src_base_e] != fx.Int64(0)) & (
                                            pptrs_e[dst_base_e] != fx.Int64(0)
                                        ):
                                            comm_ops.fence_system_release()
                                            sdma_e = cco.DevComm(dev_comm).sdma()
                                            for k in range_constexpr(4):
                                                src_va_e = (
                                                    pptrs_e[src_base_e + fx.Int32(k)]
                                                    + fx.Int64(src_slot)
                                                    * pstrides_e[
                                                        src_base_e + fx.Int32(k)
                                                    ]
                                                )
                                                dst_va_e = (
                                                    pptrs_e[dst_base_e + fx.Int32(k)]
                                                    + fx.Int64(victim_slot)
                                                    * pstrides_e[
                                                        dst_base_e + fx.Int32(k)
                                                    ]
                                                )
                                                if const_expr(k < 3):
                                                    sdma_e.put_ptr(
                                                        dst_rank,
                                                        dst_va_e,
                                                        src_va_e,
                                                        fx.Int64(region_sizes[k]),
                                                        fx.Int32(queue_id),
                                                        coop=cco.CoopScope.THREAD,
                                                        local_signal=False,
                                                        remote_signal=False,
                                                        aggregate=True,
                                                    )
                                                else:
                                                    sdma_e.put_ptr(
                                                        dst_rank,
                                                        dst_va_e,
                                                        src_va_e,
                                                        fx.Int64(region_sizes[k]),
                                                        fx.Int32(queue_id),
                                                        coop=cco.CoopScope.THREAD,
                                                        local_signal=True,
                                                        remote_signal=True,
                                                        aggregate=True,
                                                    )
                                            sdma_e.commit(
                                                dst_rank,
                                                fx.Int32(queue_id),
                                                coop=cco.CoopScope.THREAD,
                                            )
                                    lms[lms_off + fx.Int32(MIG_F_STATE)] = fx.Int32(
                                        MIG_COPYING
                                    )
                                    infl[fx.Int32(0)] = infl[fx.Int32(0)] + fx.Int32(1)
                                    ms[fx.Int32(MIG_F_STATE)] = fx.Int32(MIG_COPYING)
                                    t1_es = memrealtime()
                                    dt_es = t1_es - t0_es
                                    tel[fx.Int32(TEL_SUBMIT_CALLS)] = tel[
                                        fx.Int32(TEL_SUBMIT_CALLS)
                                    ] + fx.Int64(1)
                                    tel[fx.Int32(TEL_SUBMIT_ACTIVE)] = tel[
                                        fx.Int32(TEL_SUBMIT_ACTIVE)
                                    ] + fx.Int64(1)
                                    tel[fx.Int32(TEL_SUBMIT_TICKS)] = (
                                        tel[fx.Int32(TEL_SUBMIT_TICKS)] + dt_es
                                    )
                                    tel[fx.Int32(TEL_SUBMIT_ACTIVE_TICKS)] = (
                                        tel[fx.Int32(TEL_SUBMIT_ACTIVE_TICKS)] + dt_es
                                    )

            if tid == fx.Int32(0):
                t1_e = memrealtime()
                tel[fx.Int32(TEL_ELECT_CALLS)] = tel[
                    fx.Int32(TEL_ELECT_CALLS)
                ] + fx.Int64(1)
                tel[fx.Int32(TEL_ELECT_TICKS)] = tel[fx.Int32(TEL_ELECT_TICKS)] + (
                    t1_e - t0_e
                )

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        arg_route_state: fx.Int64,
        arg_p2p_phys: fx.Int64,
        arg_expected: fx.Int64,
        arg_mig_state: fx.Int64,
        arg_layer_mig_state: fx.Int64,
        arg_layer_mig_sig: fx.Int64,
        arg_inflight_state: fx.Int64,
        arg_sig_counts: fx.Int64,
        arg_layer_gate: fx.Int64,
        arg_policy_cfg: fx.Int64,
        arg_peer_layer_ptrs: fx.Int64,
        arg_peer_layer_strides: fx.Int64,
        arg_p2p_drain_ack: fx.Int64,
        arg_dp_ptrs: fx.Int64,
        arg_telemetry: fx.Int64,
        layer_id: fx.Int32,
        arg_algo_override: fx.Int32,
        arg_sbm_q4_override: fx.Int32,
        arg_num_passes: fx.Int32,
        stream: fx.Stream,
    ):
        _fused_direct(
            dev_comm,
            arg_route_state,
            arg_p2p_phys,
            arg_expected,
            arg_mig_state,
            arg_layer_mig_state,
            arg_layer_mig_sig,
            arg_inflight_state,
            arg_sig_counts,
            arg_layer_gate,
            arg_policy_cfg,
            arg_peer_layer_ptrs,
            arg_peer_layer_strides,
            arg_p2p_drain_ack,
            arg_dp_ptrs,
            arg_telemetry,
            layer_id,
            arg_algo_override,
            arg_sbm_q4_override,
            arg_num_passes,
        ).launch(grid=(1, 1, 1), block=(wg_size, 1, 1), stream=stream)

    return launch


class AsyncExpertMigrator:
    """Asynchronous GPU-initiated SDMA hot-expert weight migrator (Path 1).

    Uses a 2-slot symmetric CCO VMM staging window (~36 MiB/GPU for DeepSeek-V4.1-Flash)
    plus direct ``cco.Sdma.put_ptr`` reads from unregistered local PyTorch weight tensors
    (``w1``, ``w1_scale``, ``w2``, ``w2_scale``) on a dedicated SDMA queue (default ``q=2``).

    **Important:**
    1. CCO freezes ``sdma_num_queue`` on the first ``comm.create_dev_comm`` call that
       asks for SDMA queues. Initialize ``AsyncExpertMigrator`` (or create a dev_comm
       with ``sdma_queue_count >= queue_id + 1``) BEFORE ``MegaMoeOp`` freezes queues at 2.
    2. **Stream ordering:** In integrated mode (``MegaMoeOp(..., migrator=mig)``), the
       single fused kernel runs on the same stream as MoE dispatch/GEMM/combine, so
       quiesce -> SDMA submit -> wait -> copy -> publish ordering is automatic. When
       calling the standalone methods (``elect_and_quiesce`` / ``submit_async`` /
       ``commit_if_ready``) directly, callers MUST launch them on the SAME CUDA stream
       (or synchronize via events) as the MoE kernels consuming the migrated weights.
    """

    def __init__(
        self,
        comm,
        *,
        world_size: int,
        epr: int,
        num_layers: int,
        expert_byte_sizes: tuple[int, int, int, int],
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
        fused_copy_wgs: int | None = None,
        direct_ipc: bool = True,
    ) -> None:
        if world_size < 2 or world_size > 32:
            raise ValueError(f"world_size must be in [2, 32], got {world_size}")
        if epr < 1:
            raise ValueError(f"epr must be >= 1, got {epr}")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        if queue_id < 0:
            raise ValueError(f"queue_id must be >= 0, got {queue_id}")
        sizes = tuple(int(s) for s in expert_byte_sizes)
        if len(sizes) != 4 or any(s <= 0 for s in sizes):
            raise ValueError(
                f"expert_byte_sizes must be 4 positive ints (w1, w1_scale, w2, w2_scale), got {expert_byte_sizes!r}"
            )

        self.comm = comm
        self.rank = int(comm.rank)
        self.world_size = int(world_size)
        self.epr = int(epr)
        self.num_layers = int(num_layers)
        self.expert_byte_sizes: tuple[int, int, int, int] = sizes
        self.queue_id = int(queue_id)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if device is None
            else torch.device(device)
        )
        self._closed = False

        # Compute 256-byte-aligned region offsets inside each staging slot (2 slots total).
        offs: list[int] = []
        cursor = 0
        for sz in sizes:
            offs.append(cursor)
            cursor = align(cursor + sz, _STAGING_ALIGN)
        self.region_offs: tuple[int, int, int, int] = (
            offs[0],
            offs[1],
            offs[2],
            offs[3],
        )
        self.slot_bytes = cursor
        self.window_bytes = 2 * self.slot_bytes

        # Create/check dedicated weight device communicator with sdma_queue_count >= queue_id + 1.
        reqs = CCODevCommRequirements()
        reqs.gda_connection_type = GDA_CONNECTION_NONE
        reqs.gda_signal_count = 0
        reqs.gda_counter_count = 0
        reqs.sdma_queue_count = max(3, self.queue_id + 1)
        self.weight_dev_comm = comm.create_dev_comm(reqs)

        if self.weight_dev_comm.lsa_size != self.world_size:
            got_lsa = self.weight_dev_comm.lsa_size
            self.weight_dev_comm.close()
            self.weight_dev_comm = None
            raise RuntimeError(
                f"AsyncExpertMigrator requires all {self.world_size} ranks in one LSA domain, "
                f"got lsa_size={got_lsa}"
            )
        got_q = getattr(self.weight_dev_comm, "sdma_num_queue", None)
        if got_q is not None and got_q < self.queue_id + 1:
            self.weight_dev_comm.close()
            self.weight_dev_comm = None
            raise RuntimeError(
                f"AsyncExpertMigrator needs queue_id={self.queue_id} (sdma_num_queue >= "
                f"{self.queue_id + 1}), but communicator has sdma_num_queue={got_q}. "
                "Ensure MORI_ENABLE_SDMA=1 and initialize AsyncExpertMigrator (or a dev_comm "
                f"with sdma_queue_count >= {self.queue_id + 1}) before MegaMoeOp freezes queues."
            )

        self.direct_ipc = bool(direct_ipc)
        self._ipc_opened: dict[tuple[int, bytes], int] = {}
        if self.direct_ipc:
            # Zero-staging direct HIP IPC mode: 0 MiB staging VRAM!
            # Only allocate a tiny 320-byte symmetric metadata buffer to exchange HIP IPC handles
            # across peers inside register_layer() with zero torch.distributed dependency.
            self.window_bytes = 0
            self._staging_mem = None
            self._staging_win = None
            self.local_staging_base = 0
            self.p2p_staging_base = None
            # 320 B for 4-region HIP IPC handle exchange + 64 B aligned drain_ack slot.
            self._ipc_meta_mem = comm.alloc_mem(4 * _IPC_META_REC_BYTES + 64)
            self._ipc_meta_win = comm.register_window(
                self._ipc_meta_mem.ptr, self._ipc_meta_mem.size
            )
            from_gpu_ptr(
                self._ipc_meta_mem.ptr, (self._ipc_meta_mem.size,), torch.uint8
            ).zero_()
            self._ipc_meta_peers = peer_ptrs(
                self.weight_dev_comm, self._ipc_meta_mem.ptr, self.world_size
            )
            self._drain_ack_peers = torch.tensor(
                [p + 4 * _IPC_META_REC_BYTES for p in self._ipc_meta_peers],
                dtype=torch.int64,
                device=self.device,
            )
        else:
            self._ipc_meta_mem = None
            self._ipc_meta_win = None
            self._ipc_meta_peers = None
            self._drain_ack_peers = None
            self._staging_mem = comm.alloc_mem(self.window_bytes)
            self._staging_win = comm.register_window(
                self._staging_mem.ptr, self._staging_mem.size
            )
            from_gpu_ptr(
                self._staging_mem.ptr, (self._staging_mem.size,), torch.uint8
            ).zero_()
            self.local_staging_base = int(self._staging_mem.ptr)
            p2p = peer_ptrs(
                self.weight_dev_comm, self._staging_mem.ptr, self.world_size
            )
            self.p2p_staging_base = torch.tensor(
                p2p, dtype=torch.int64, device=self.device
            )

        # Fixed GPU FSM state, per-layer concurrent direct-IPC FSM state, per-(src, dst)
        # monotonic signal table, and layer pointer tables.
        self.mig_state = torch.zeros(
            MIG_STATE_WORDS, dtype=torch.int32, device=self.device
        )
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
        self.layer_ptrs = torch.zeros(
            (self.num_layers, 4), dtype=torch.int64, device=self.device
        )
        self.layer_strides = torch.zeros(
            (self.num_layers, 4), dtype=torch.int64, device=self.device
        )
        self.peer_layer_ptrs = torch.zeros(
            (self.num_layers, self.world_size, 4), dtype=torch.int64, device=self.device
        )
        self.peer_layer_strides = torch.zeros(
            (self.num_layers, self.world_size, 4), dtype=torch.int64, device=self.device
        )
        self.layer_gate_state = torch.zeros(
            (self.num_layers, 2), dtype=torch.int32, device=self.device
        )
        self.telemetry = torch.zeros(
            (TEL_WORDS,), dtype=torch.int64, device=self.device
        )
        self.rank_loads_scratch = torch.zeros(
            (self.world_size,), dtype=torch.int64, device=self.device
        )
        self.decode_primary_ptrs = torch.zeros(
            (self.num_layers,), dtype=torch.int64, device=self.device
        )
        self.policy_cfg = torch.zeros(
            (CFG_WORDS,), dtype=torch.int32, device=self.device
        )
        num_cu = int(
            torch.cuda.get_device_properties(self.device).multi_processor_count
        )
        self._fused_copy_wgs = (
            min(_FUSED_COPY_WGS, max(1, num_cu))
            if fused_copy_wgs is None
            else max(1, min(int(fused_copy_wgs), num_cu))
        )
        self._fused_kernels: dict[tuple[int, bool], object] = {}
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
            max_inflight=max_inflight if self.direct_ipc else 1,
        )
        self._registered_layers: set[int] = set()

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
    ) -> None:
        """Hot-swap GPU-side EPLB election/commit policy parameters with zero recompilation."""
        self._check_open()
        cfg = self.policy_cfg.cpu().tolist()
        eff_max_inf = (
            None
            if max_inflight is None
            else (int(max_inflight) if self.direct_ipc else 1)
        )
        updates = (
            (CFG_MIN_RATIO_NUM, min_ratio_num),
            (CFG_MIN_RATIO_DEN, min_ratio_den),
            (CFG_COMMIT_DELAY, commit_delay),
            (CFG_SKEW_NUM, skew_num),
            (CFG_SKEW_DEN, skew_den),
            (CFG_MIN_SKEW_STREAK, min_skew_streak),
            (CFG_MIN_TOTAL_EMA, min_total_ema),
            (CFG_COOLDOWN_STEPS, cooldown_steps),
            (CFG_ELECT_INTERVAL, elect_interval),
            (CFG_MAX_INFLIGHT, eff_max_inf),
        )
        for idx, val in updates:
            if val is not None:
                cfg[idx] = int(val)
        if cfg[CFG_MIN_RATIO_DEN] <= 0 or cfg[CFG_SKEW_DEN] <= 0:
            raise ValueError("min_ratio_den and skew_den must be > 0")
        if cfg[CFG_COMMIT_DELAY] < 1:
            raise ValueError(f"commit_delay must be >= 1, got {cfg[CFG_COMMIT_DELAY]}")
        if cfg[CFG_ELECT_INTERVAL] < 1:
            raise ValueError(
                f"elect_interval must be >= 1, got {cfg[CFG_ELECT_INTERVAL]}"
            )
        if cfg[CFG_MAX_INFLIGHT] < 1:
            raise ValueError(f"max_inflight must be >= 1, got {cfg[CFG_MAX_INFLIGHT]}")
        self.policy_cfg.copy_(torch.tensor(cfg, dtype=torch.int32, device=self.device))

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("AsyncExpertMigrator has been closed")

    def _stream(self, stream: torch.cuda.Stream | None) -> torch.cuda.Stream:
        return torch.cuda.current_stream(self.device) if stream is None else stream

    def register_layer(
        self,
        layer_id: int,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        decode_primary: torch.Tensor | None = None,
    ) -> None:
        """Register unregistered PyTorch weight tensors for ``layer_id``."""
        self._check_open()
        lid = int(layer_id)
        if lid < 0 or lid >= self.num_layers:
            raise ValueError(f"layer_id {lid} out of range [0, {self.num_layers})")

        tensors: Sequence[tuple[str, torch.Tensor]] = (
            ("w1", w1),
            ("w1_scale", w1_scale),
            ("w2", w2),
            ("w2_scale", w2_scale),
        )
        ptrs: list[int] = []
        strides: list[int] = []
        for (name, t), expected_bytes in zip(tensors, self.expert_byte_sizes):
            if not t.is_cuda or t.device != self.device:
                raise ValueError(
                    f"{name} must be on device {self.device}, got {t.device}"
                )
            if not t.is_contiguous():
                raise ValueError(f"{name} must be contiguous")
            total_bytes = int(t.numel()) * int(t.element_size())
            if total_bytes != self.epr * expected_bytes:
                raise ValueError(
                    f"{name} total byte size mismatch: got {total_bytes} (shape={tuple(t.shape)}), "
                    f"expected epr({self.epr}) * {expected_bytes} = {self.epr * expected_bytes}"
                )
            stride_bytes = expected_bytes
            ptrs.append(int(t.data_ptr()))
            strides.append(stride_bytes)

        self.layer_ptrs[lid].copy_(
            torch.tensor(ptrs, dtype=torch.int64, device=self.device)
        )
        self.layer_strides[lid].copy_(
            torch.tensor(strides, dtype=torch.int64, device=self.device)
        )
        if self.direct_ipc:
            local_buf = bytearray(4 * _IPC_META_REC_BYTES)
            for k in range(4):
                hb, off_b = _hip_ipc_export(ptrs[k])
                rec = hb + struct.pack("<QQ", off_b, strides[k])
                local_buf[k * _IPC_META_REC_BYTES : (k + 1) * _IPC_META_REC_BYTES] = rec
            local_dev = from_gpu_ptr(
                self._ipc_meta_mem.ptr, (4 * _IPC_META_REC_BYTES,), torch.uint8
            )
            local_dev.copy_(
                torch.frombuffer(local_buf, dtype=torch.uint8).to(self.device)
            )
            torch.cuda.synchronize(self.device)
            self.comm.barrier()

            peer_ptrs_cpu = [[0] * 4 for _ in range(self.world_size)]
            peer_strides_cpu = [[0] * 4 for _ in range(self.world_size)]
            for r in range(self.world_size):
                if r == self.rank:
                    for k in range(4):
                        peer_ptrs_cpu[r][k] = ptrs[k]
                        peer_strides_cpu[r][k] = strides[k]
                else:
                    peer_dev = from_gpu_ptr(
                        self._ipc_meta_peers[r],
                        (4 * _IPC_META_REC_BYTES,),
                        torch.uint8,
                    )
                    raw = bytes(peer_dev.cpu().tolist())
                    for k in range(4):
                        rec = raw[
                            k * _IPC_META_REC_BYTES : (k + 1) * _IPC_META_REC_BYTES
                        ]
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
        dp_va = 0 if decode_primary is None else int(decode_primary.data_ptr())
        self.decode_primary_ptrs[lid] = dp_va
        self._registered_layers.add(lid)

    def _get_fused_kernel(self, phys_cnt_stride: int, slot_direct: bool):
        key = (int(phys_cnt_stride), bool(slot_direct), self.direct_ipc)
        exe = self._fused_kernels.get(key)
        if exe is None:
            if self.direct_ipc:
                exe = _build_fused_lplb_eplb_direct_kernel(
                    self.rank,
                    self.world_size,
                    self.epr,
                    self.queue_id,
                    self.expert_byte_sizes,
                    int(phys_cnt_stride),
                    bool(slot_direct),
                )
            else:
                exe = _build_fused_lplb_eplb_kernel(
                    self.rank,
                    self.world_size,
                    self.epr,
                    self.queue_id,
                    self.slot_bytes,
                    self.region_offs,
                    self.expert_byte_sizes,
                    int(phys_cnt_stride),
                    bool(slot_direct),
                    self._fused_copy_wgs,
                )
            self._fused_kernels[key] = exe
        return exe

    def warmup_fused(
        self,
        *,
        phys_cnt_stride: int,
        slot_direct: bool,
        p2p_phys_cnt_ptr: int,
        expected_ptr: int,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Compile and dry-run the fused LPLB+EPLB kernel as a side-effect-free no-op."""
        import flydsl.expr as fx

        self._check_open()
        st = self._stream(stream)
        scratch_rs = torch.zeros(ROUTE_STATE_HDR, dtype=torch.int32, device=self.device)
        scratch_rs[8] = LPLB_ALGO_OFF
        scratch_ms = torch.zeros(MIG_STATE_WORDS, dtype=torch.int32, device=self.device)
        scratch_ms[MIG_F_STATE] = -1
        scratch_sig = torch.zeros(
            (self.world_size, self.world_size), dtype=torch.int64, device=self.device
        )
        scratch_lg = torch.zeros(
            (self.num_layers, 2), dtype=torch.int32, device=self.device
        )
        scratch_tel = torch.zeros((TEL_WORDS,), dtype=torch.int64, device=self.device)
        exe = self._get_fused_kernel(phys_cnt_stride, slot_direct)
        if self.direct_ipc:
            scratch_lms = torch.zeros(
                (self.num_layers, MIG_STATE_WORDS),
                dtype=torch.int32,
                device=self.device,
            )
            scratch_lms[:, MIG_F_STATE] = -1
            scratch_lsig = torch.zeros(
                (self.num_layers,), dtype=torch.int64, device=self.device
            )
            scratch_infl = torch.zeros((4,), dtype=torch.int32, device=self.device)
            _run_compiled(
                exe,
                fx.Int64(self.weight_dev_comm.ptr),
                fx.Int64(scratch_rs.data_ptr()),
                fx.Int64(p2p_phys_cnt_ptr),
                fx.Int64(expected_ptr),
                fx.Int64(scratch_ms.data_ptr()),
                fx.Int64(scratch_lms.data_ptr()),
                fx.Int64(scratch_lsig.data_ptr()),
                fx.Int64(scratch_infl.data_ptr()),
                fx.Int64(scratch_sig.data_ptr()),
                fx.Int64(scratch_lg.data_ptr()),
                fx.Int64(self.policy_cfg.data_ptr()),
                fx.Int64(self.peer_layer_ptrs.data_ptr()),
                fx.Int64(self.peer_layer_strides.data_ptr()),
                fx.Int64(self._drain_ack_peers.data_ptr()),
                fx.Int64(self.decode_primary_ptrs.data_ptr()),
                fx.Int64(scratch_tel.data_ptr()),
                fx.Int32(0),
                fx.Int32(-1),
                fx.Int32(0),
                fx.Int32(1),
                fx.Stream(st.cuda_stream),
            )
        else:
            _run_compiled(
                exe,
                fx.Int64(self.weight_dev_comm.ptr),
                fx.Int64(scratch_rs.data_ptr()),
                fx.Int64(p2p_phys_cnt_ptr),
                fx.Int64(expected_ptr),
                fx.Int64(scratch_ms.data_ptr()),
                fx.Int64(scratch_sig.data_ptr()),
                fx.Int64(scratch_lg.data_ptr()),
                fx.Int64(self.policy_cfg.data_ptr()),
                fx.Int64(self.p2p_staging_base.data_ptr()),
                fx.Int64(self.local_staging_base),
                fx.Int64(self.layer_ptrs.data_ptr()),
                fx.Int64(self.layer_strides.data_ptr()),
                fx.Int64(self.decode_primary_ptrs.data_ptr()),
                fx.Int64(scratch_tel.data_ptr()),
                fx.Int32(0),
                fx.Int32(-1),
                fx.Int32(0),
                fx.Int32(1),
                fx.Stream(st.cuda_stream),
            )

    def launch_fused_step(
        self,
        route_state: torch.Tensor,
        *,
        layer_id: int,
        p2p_phys_cnt_ptr: int,
        expected_ptr: int,
        phys_cnt_stride: int,
        slot_direct: bool,
        algo_override: int = -1,
        sbm_q4_override: int = 0,
        num_passes: int = 1,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Launch the single fused LPLB + Async SDMA EPLB kernel (zero host scheduling)."""
        import flydsl.expr as fx

        self._check_open()
        st = self._stream(stream)
        exe = self._get_fused_kernel(phys_cnt_stride, slot_direct)
        if self.direct_ipc:
            _run_compiled(
                exe,
                fx.Int64(self.weight_dev_comm.ptr),
                fx.Int64(route_state.data_ptr()),
                fx.Int64(p2p_phys_cnt_ptr),
                fx.Int64(expected_ptr),
                fx.Int64(self.mig_state.data_ptr()),
                fx.Int64(self.layer_mig_state.data_ptr()),
                fx.Int64(self.layer_mig_sig.data_ptr()),
                fx.Int64(self.inflight_state.data_ptr()),
                fx.Int64(self.sig_counts.data_ptr()),
                fx.Int64(self.layer_gate_state.data_ptr()),
                fx.Int64(self.policy_cfg.data_ptr()),
                fx.Int64(self.peer_layer_ptrs.data_ptr()),
                fx.Int64(self.peer_layer_strides.data_ptr()),
                fx.Int64(self._drain_ack_peers.data_ptr()),
                fx.Int64(self.decode_primary_ptrs.data_ptr()),
                fx.Int64(self.telemetry.data_ptr()),
                fx.Int32(int(layer_id)),
                fx.Int32(int(algo_override)),
                fx.Int32(int(sbm_q4_override)),
                fx.Int32(int(num_passes)),
                fx.Stream(st.cuda_stream),
            )
        else:
            _run_compiled(
                exe,
                fx.Int64(self.weight_dev_comm.ptr),
                fx.Int64(route_state.data_ptr()),
                fx.Int64(p2p_phys_cnt_ptr),
                fx.Int64(expected_ptr),
                fx.Int64(self.mig_state.data_ptr()),
                fx.Int64(self.sig_counts.data_ptr()),
                fx.Int64(self.layer_gate_state.data_ptr()),
                fx.Int64(self.policy_cfg.data_ptr()),
                fx.Int64(self.p2p_staging_base.data_ptr()),
                fx.Int64(self.local_staging_base),
                fx.Int64(self.layer_ptrs.data_ptr()),
                fx.Int64(self.layer_strides.data_ptr()),
                fx.Int64(self.decode_primary_ptrs.data_ptr()),
                fx.Int64(self.telemetry.data_ptr()),
                fx.Int32(int(layer_id)),
                fx.Int32(int(algo_override)),
                fx.Int32(int(sbm_q4_override)),
                fx.Int32(int(num_passes)),
                fx.Stream(st.cuda_stream),
            )

    def warmup(
        self,
        route_state: torch.Tensor,
        *,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Compile and cache all FlyDSL kernels as safe no-ops before CUDA Graph capture."""
        import flydsl.expr as fx

        self._check_open()
        st = self._stream(stream)
        # Scratch mig_state with state=-1 ensures every kernel exits immediately with no side effects.
        scratch_ms = torch.zeros(MIG_STATE_WORDS, dtype=torch.int32, device=self.device)
        scratch_ms[MIG_F_STATE] = -1
        scratch_sig = torch.zeros(
            (self.world_size, self.world_size), dtype=torch.int64, device=self.device
        )

        q_exe = _build_quiesce_slot_kernel(self.world_size, self.epr)
        _run_compiled(
            q_exe,
            fx.Int64(route_state.data_ptr()),
            fx.Int64(scratch_ms.data_ptr()),
            fx.Int64(scratch_sig.data_ptr()),
            fx.Int32(0),
            fx.Int32(0),
            fx.Int32(1),
            fx.Int32(0),
            fx.Int32(0),
            fx.Int32(1),
            fx.Int32(0),
            fx.Int32(0),
            fx.Stream(st.cuda_stream),
        )

        scratch_lg = torch.zeros(
            (self.num_layers, 2), dtype=torch.int32, device=self.device
        )
        scratch_tel = torch.zeros((TEL_WORDS,), dtype=torch.int64, device=self.device)
        eq_exe = _build_elect_and_quiesce_kernel(self.world_size, self.epr)
        _run_compiled(
            eq_exe,
            fx.Int64(route_state.data_ptr()),
            fx.Int64(scratch_ms.data_ptr()),
            fx.Int64(scratch_sig.data_ptr()),
            fx.Int64(scratch_lg.data_ptr()),
            fx.Int64(scratch_tel.data_ptr()),
            fx.Int64(self.rank_loads_scratch.data_ptr()),
            fx.Int64(0),
            fx.Int32(0),
            fx.Int32(5),
            fx.Int32(4),
            fx.Int32(2),
            fx.Int32(5),
            fx.Int32(4),
            fx.Int32(8),
            fx.Int32(4096),
            fx.Int32(64),
            fx.Int32(1),
            fx.Stream(st.cuda_stream),
        )

        if self.direct_ipc:
            sub_exe = _build_submit_direct_kernel(
                self.rank,
                self.world_size,
                self.queue_id,
                self.expert_byte_sizes,
            )
            _run_compiled(
                sub_exe,
                fx.Int64(self.weight_dev_comm.ptr),
                fx.Int64(scratch_ms.data_ptr()),
                fx.Int64(self.peer_layer_ptrs.data_ptr()),
                fx.Int64(self.peer_layer_strides.data_ptr()),
                fx.Int64(self._drain_ack_peers.data_ptr()),
                fx.Int64(scratch_tel.data_ptr()),
                fx.Int32(-1),
                fx.Stream(st.cuda_stream),
            )
            com_exe = _build_commit_direct_kernel(
                self.rank, self.world_size, self.epr, self.queue_id
            )
            _run_compiled(
                com_exe,
                fx.Int64(self.weight_dev_comm.ptr),
                fx.Int64(route_state.data_ptr()),
                fx.Int64(scratch_ms.data_ptr()),
                fx.Int64(scratch_sig.data_ptr()),
                fx.Int64(scratch_tel.data_ptr()),
                fx.Int32(-1),
                fx.Int32(0),
                fx.Stream(st.cuda_stream),
            )
        else:
            sub_exe = _build_submit_async_kernel(
                self.rank,
                self.queue_id,
                self.slot_bytes,
                self.region_offs,
                self.expert_byte_sizes,
            )
            _run_compiled(
                sub_exe,
                fx.Int64(self.weight_dev_comm.ptr),
                fx.Int64(scratch_ms.data_ptr()),
                fx.Int64(self.p2p_staging_base.data_ptr()),
                fx.Int64(self.layer_ptrs.data_ptr()),
                fx.Int64(self.layer_strides.data_ptr()),
                fx.Int64(scratch_tel.data_ptr()),
                fx.Int32(-1),
                fx.Stream(st.cuda_stream),
            )

            wait_exe, copy_exe = _build_commit_async_kernels(
                self.rank,
                self.world_size,
                self.epr,
                self.queue_id,
                self.slot_bytes,
                self.region_offs,
                self.expert_byte_sizes,
                _COPY_WGS,
            )
            _run_compiled(
                wait_exe,
                fx.Int64(self.weight_dev_comm.ptr),
                fx.Int64(route_state.data_ptr()),
                fx.Int64(scratch_ms.data_ptr()),
                fx.Int64(scratch_sig.data_ptr()),
                fx.Int64(scratch_tel.data_ptr()),
                fx.Int32(-1),
                fx.Int32(0),
                fx.Stream(st.cuda_stream),
            )
            _run_compiled(
                copy_exe,
                fx.Int64(route_state.data_ptr()),
                fx.Int64(scratch_ms.data_ptr()),
                fx.Int64(self.local_staging_base),
                fx.Int64(self.layer_ptrs.data_ptr()),
                fx.Int64(self.layer_strides.data_ptr()),
                fx.Int64(scratch_tel.data_ptr()),
                fx.Stream(st.cuda_stream),
            )

    def quiesce_slot(
        self,
        route_state: torch.Tensor,
        *,
        layer_id: int,
        hot_logical: int,
        victim_logical: int,
        src_rank: int,
        src_slot: int,
        dst_rank: int,
        victim_slot: int,
        commit_step: int,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Quiesce a specific victim slot on GPU and transition ``IDLE -> QUIESCED``."""
        import flydsl.expr as fx

        self._check_open()
        if (
            route_state.dtype != torch.int32
            or not route_state.is_contiguous()
            or route_state.numel() < ROUTE_STATE_HDR
        ):
            raise ValueError(
                "route_state must be a contiguous int32 tensor from make_route_state()"
            )
        if int(src_rank) == int(dst_rank):
            raise ValueError(f"src_rank and dst_rank must differ, got {src_rank}")
        st = self._stream(stream)
        exe = _build_quiesce_slot_kernel(self.world_size, self.epr)
        _run_compiled(
            exe,
            fx.Int64(route_state.data_ptr()),
            fx.Int64(self.mig_state.data_ptr()),
            fx.Int64(self.sig_counts.data_ptr()),
            fx.Int32(int(layer_id)),
            fx.Int32(int(hot_logical)),
            fx.Int32(int(victim_logical)),
            fx.Int32(int(src_rank)),
            fx.Int32(int(src_slot)),
            fx.Int32(int(dst_rank)),
            fx.Int32(int(victim_slot)),
            fx.Int32(int(commit_step)),
            fx.Stream(st.cuda_stream),
        )

    def elect_and_quiesce(
        self,
        route_state: torch.Tensor,
        *,
        layer_id: int,
        min_ratio_num: int = 5,
        min_ratio_den: int = 4,
        commit_delay: int = 2,
        skew_num: int = 5,
        skew_den: int = 4,
        min_skew_streak: int = 3,
        min_total_ema: int = 4096,
        cooldown_steps: int = 64,
        elect_interval: int = 1,
        decode_primary: torch.Tensor | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """4-gate sustained-skew GPU election + victim quiesce (zero host sync, CUDA-Graph safe)."""
        import flydsl.expr as fx

        self._check_open()
        if (
            route_state.dtype != torch.int32
            or not route_state.is_contiguous()
            or route_state.numel() < ROUTE_STATE_HDR
        ):
            raise ValueError(
                "route_state must be a contiguous int32 tensor from make_route_state()"
            )
        if min_ratio_num < 0 or min_ratio_den <= 0:
            raise ValueError(
                f"invalid ratio {min_ratio_num}/{min_ratio_den}: need num >= 0 and den > 0"
            )
        if (
            skew_num < 0
            or skew_den <= 0
            or min_skew_streak < 1
            or cooldown_steps < 0
            or elect_interval < 1
        ):
            raise ValueError("invalid skew/streak/cooldown/interval gate parameters")
        st = self._stream(stream)
        exe = _build_elect_and_quiesce_kernel(self.world_size, self.epr)
        _run_compiled(
            exe,
            fx.Int64(route_state.data_ptr()),
            fx.Int64(self.mig_state.data_ptr()),
            fx.Int64(self.sig_counts.data_ptr()),
            fx.Int64(self.layer_gate_state.data_ptr()),
            fx.Int64(self.telemetry.data_ptr()),
            fx.Int64(self.rank_loads_scratch.data_ptr()),
            fx.Int64(
                int(decode_primary.data_ptr()) if decode_primary is not None else 0
            ),
            fx.Int32(int(layer_id)),
            fx.Int32(int(min_ratio_num)),
            fx.Int32(int(min_ratio_den)),
            fx.Int32(int(commit_delay)),
            fx.Int32(int(skew_num)),
            fx.Int32(int(skew_den)),
            fx.Int32(int(min_skew_streak)),
            fx.Int32(int(min_total_ema)),
            fx.Int32(int(cooldown_steps)),
            fx.Int32(int(elect_interval)),
            fx.Stream(st.cuda_stream),
        )

    def submit_async(
        self,
        layer_id: int | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Non-blocking 1-WG SDMA submission on ``queue_id`` (``QUIESCED -> COPYING``)."""
        import flydsl.expr as fx

        self._check_open()
        st = self._stream(stream)
        if self.direct_ipc:
            exe = _build_submit_direct_kernel(
                self.rank,
                self.world_size,
                self.queue_id,
                self.expert_byte_sizes,
            )
            _run_compiled(
                exe,
                fx.Int64(self.weight_dev_comm.ptr),
                fx.Int64(self.mig_state.data_ptr()),
                fx.Int64(self.peer_layer_ptrs.data_ptr()),
                fx.Int64(self.peer_layer_strides.data_ptr()),
                fx.Int64(self._drain_ack_peers.data_ptr()),
                fx.Int64(self.telemetry.data_ptr()),
                fx.Int32(-1 if layer_id is None else int(layer_id)),
                fx.Stream(st.cuda_stream),
            )
        else:
            exe = _build_submit_async_kernel(
                self.rank,
                self.queue_id,
                self.slot_bytes,
                self.region_offs,
                self.expert_byte_sizes,
            )
            _run_compiled(
                exe,
                fx.Int64(self.weight_dev_comm.ptr),
                fx.Int64(self.mig_state.data_ptr()),
                fx.Int64(self.p2p_staging_base.data_ptr()),
                fx.Int64(self.layer_ptrs.data_ptr()),
                fx.Int64(self.layer_strides.data_ptr()),
                fx.Int64(self.telemetry.data_ptr()),
                fx.Int32(-1 if layer_id is None else int(layer_id)),
                fx.Stream(st.cuda_stream),
            )

    def commit_async(
        self,
        route_state: torch.Tensor,
        layer_id: int | None = None,
        *,
        force: bool = False,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Finalize migration on GPU: wait/quiet, HBM3E weight copy, publish ``route_state``."""
        import flydsl.expr as fx

        self._check_open()
        if (
            route_state.dtype != torch.int32
            or not route_state.is_contiguous()
            or route_state.numel() < ROUTE_STATE_HDR
        ):
            raise ValueError(
                "route_state must be a contiguous int32 tensor from make_route_state()"
            )
        st = self._stream(stream)
        if self.direct_ipc:
            com_exe = _build_commit_direct_kernel(
                self.rank, self.world_size, self.epr, self.queue_id
            )
            _run_compiled(
                com_exe,
                fx.Int64(self.weight_dev_comm.ptr),
                fx.Int64(route_state.data_ptr()),
                fx.Int64(self.mig_state.data_ptr()),
                fx.Int64(self.sig_counts.data_ptr()),
                fx.Int64(self.telemetry.data_ptr()),
                fx.Int32(-1 if layer_id is None else int(layer_id)),
                fx.Int32(1 if force else 0),
                fx.Stream(st.cuda_stream),
            )
        else:
            wait_exe, copy_exe = _build_commit_async_kernels(
                self.rank,
                self.world_size,
                self.epr,
                self.queue_id,
                self.slot_bytes,
                self.region_offs,
                self.expert_byte_sizes,
                _COPY_WGS,
            )
            _run_compiled(
                wait_exe,
                fx.Int64(self.weight_dev_comm.ptr),
                fx.Int64(route_state.data_ptr()),
                fx.Int64(self.mig_state.data_ptr()),
                fx.Int64(self.sig_counts.data_ptr()),
                fx.Int64(self.telemetry.data_ptr()),
                fx.Int32(-1 if layer_id is None else int(layer_id)),
                fx.Int32(1 if force else 0),
                fx.Stream(st.cuda_stream),
            )
            _run_compiled(
                copy_exe,
                fx.Int64(route_state.data_ptr()),
                fx.Int64(self.mig_state.data_ptr()),
                fx.Int64(self.local_staging_base),
                fx.Int64(self.layer_ptrs.data_ptr()),
                fx.Int64(self.layer_strides.data_ptr()),
                fx.Int64(self.telemetry.data_ptr()),
                fx.Stream(st.cuda_stream),
            )

    def snapshot_telemetry(self) -> dict[str, float]:
        """Read GPU telemetry counters (100 MHz memrealtime -> microseconds). Call outside CUDA Graph."""
        t = self.telemetry.detach().cpu().tolist()
        tick_us = 0.01  # 100 MHz clock => 10 ns/tick
        elect_calls = max(1, int(t[TEL_ELECT_CALLS]))
        submit_active = max(1, int(t[TEL_SUBMIT_ACTIVE]))
        commit_active = max(1, int(t[TEL_COMMIT_ACTIVE]))
        commit_noop = max(1, int(t[TEL_COMMIT_CALLS]) - int(t[TEL_COMMIT_ACTIVE]))
        return {
            "elect_calls": int(t[TEL_ELECT_CALLS]),
            "elections_ok": int(t[TEL_ELECTIONS_OK]),
            "elect_total_us": t[TEL_ELECT_TICKS] * tick_us,
            "elect_avg_us": (t[TEL_ELECT_TICKS] * tick_us) / elect_calls,
            "submit_calls": int(t[TEL_SUBMIT_CALLS]),
            "submit_active": int(t[TEL_SUBMIT_ACTIVE]),
            "submit_total_us": t[TEL_SUBMIT_TICKS] * tick_us,
            "submit_active_avg_us": (
                (t[TEL_SUBMIT_ACTIVE_TICKS] * tick_us) / submit_active
                if t[TEL_SUBMIT_ACTIVE]
                else 0.0
            ),
            "commit_calls": int(t[TEL_COMMIT_CALLS]),
            "commit_active": int(t[TEL_COMMIT_ACTIVE]),
            "commit_wait_total_us": t[TEL_COMMIT_WAIT_TICKS] * tick_us,
            "commit_wait_avg_us": (
                (t[TEL_COMMIT_WAIT_TICKS] * tick_us) / commit_active
                if t[TEL_COMMIT_ACTIVE]
                else 0.0
            ),
            "commit_copy_total_us": t[TEL_COMMIT_COPY_TICKS] * tick_us,
            "commit_copy_avg_us": (
                (t[TEL_COMMIT_COPY_TICKS] * tick_us) / commit_active
                if t[TEL_COMMIT_ACTIVE]
                else 0.0
            ),
            "commit_noop_avg_us": (t[TEL_COMMIT_NOOP_TICKS] * tick_us) / commit_noop,
            "total_eplb_gpu_us": (
                t[TEL_ELECT_TICKS]
                + t[TEL_SUBMIT_TICKS]
                + t[TEL_COMMIT_WAIT_TICKS]
                + t[TEL_COMMIT_COPY_TICKS]
                + t[TEL_COMMIT_NOOP_TICKS]
            )
            * tick_us,
        }

    def close(self) -> None:
        """Release CCO window, staging memory, and weight device communicator."""
        if self._closed:
            return
        self._closed = True
        for base_va in self._ipc_opened.values():
            _hip_ipc_close(base_va)
        self._ipc_opened.clear()
        for attr in (
            "_ipc_meta_win",
            "_ipc_meta_mem",
            "_staging_win",
            "_staging_mem",
            "weight_dev_comm",
        ):
            res = getattr(self, attr, None)
            if res is not None:
                res.close()
                setattr(self, attr, None)

    def __enter__(self) -> "AsyncExpertMigrator":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
