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
(``IDLE=0 -> QUIESCED=1 -> COPYING=2 -> IDLE=0``) via zero-staging direct HIP IPC:

* 0 MiB staging VRAM: ``register_layer`` exchanges 64-byte HIP IPC handles across peers
  through a 384-byte symmetric metadata buffer (which also hosts the 64-byte epoch-tagged
  ``drain_ack`` handshake slot).
* ``cco.Sdma.put_ptr`` writes directly from source PyTorch weight VAs
  (``w1``, ``w1_scale``, ``w2``, ``w2_scale``) into destination live weight slots on a
  dedicated SDMA queue (default ``queue_id=2``, isolated from ``MegaMoeOp`` ``q=0, 1``).
* A single 1-WG fused GPU kernel executes LPLB ``route_state_update``, SDMA commit/publish,
  regime-aware 4-gate election (Prefill equal-share vs Decode primary-replica affine
  ``sbm_q4 + ema`` HBM cost with raw-EMA idle filtering), and immediate ``drain_ack``-gated
  direct SDMA submission with bounded per-layer concurrency (``max_inflight``).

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
from ._vendor.tensor_shim import _run_compiled, ptr_buf_tensor
from .device import memrealtime
from .route_state import (
    LPLB_ALGO_DECODE,
    LPLB_ALGO_OFF,
    ROUTE_LUT_SLOTS,
    ROUTE_STATE_HDR,
    fast_eplb_resolve_id,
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

# telemetry int64[13] layout (100 MHz memrealtime ticks = 10 ns/tick):
TEL_WORDS = 13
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
TEL_SWAPS = 12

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
_COPY_THREADS = 256


_HIP_IPC_HANDLE_BYTES = 64
_IPC_META_REC_BYTES = 80  # 64B hipIpcMemHandle_t + 8B offset + 8B stride
_HIP_LIB = None


class _HipIpcMemHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_ubyte * _HIP_IPC_HANDLE_BYTES)]


def _get_hip_lib():
    """Reuse mori's already-loaded libamdhip64 handle (handles pip-bundled ROCm too)."""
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
def _build_drain_sdma_kernel(rank: int, world_size: int, queue_id: int):
    """1-WG kernel to drain all pending SDMA transfers on ``queue_id`` for this rank."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr
    import mori.cco.device.flydsl as cco

    from ._vendor import comm_ops
    from ._vendor.tensor_shim import ptr_buf_tensor

    ws = int(world_size)

    @flyc.kernel(
        name=f"async_eplb_drain_sdma_r{rank}_w{ws}_q{queue_id}",
        known_block_size=[64, 1, 1],
    )
    def _drain(dev_comm: fx.Int64, arg_sig_counts: fx.Int64):
        tid = fx.Int32(fx.thread_idx.x)
        if tid == fx.Int32(0):
            sigs = ptr_buf_tensor(arg_sig_counts, fx.Int64)
            sdma = cco.DevComm(dev_comm).sdma()
            for peer in range_constexpr(ws):
                if peer != rank:
                    # Wait for any outbound SDMA copies we submitted to peer.
                    out_sig = sigs[fx.Int32(rank * ws + peer)]
                    if out_sig > fx.Int64(0):
                        sdma.quiet_queue(fx.Int32(peer), fx.Int32(queue_id))
                    # Wait for any inbound SDMA copies peer submitted to us.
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

    n_reg = len(region_sizes)
    rloads_bytes = ws * wg_size * 8
    final_rloads_off = rloads_bytes
    hot_red_off = final_rloads_off + ws * 8
    vic_red_off = hot_red_off + num_waves * 24
    multi_cnt_off = vic_red_off + num_waves * 24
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
            f"_nr{n_reg}_ps{int(phys_cnt_stride)}_d{int(slot_direct)}_v9"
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
        arg_route_in_ids: fx.Int64,
        arg_route_out_ids: fx.Int64,
        arg_route_state_cur: fx.Int64,
        route_n_total: fx.Int32,
        route_topk: fx.Int32,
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
                r_tok = r_idx // route_topk
                r_out[r_idx] = fast_eplb_resolve_id(
                    r_st, r_in[r_idx], r_tok, rank=rank, num_slots=ROUTE_LUT_SLOTS
                )
        else:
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
            is_post_step = arg_num_passes <= fx.Int32(0)
            post_allow_elect = arg_num_passes == fx.Int32(0)
            is_active = algo_pre != fx.Int32(LPLB_ALGO_OFF)
            did_lplb_update = (
                (not is_post_step)
                & is_active
                & ((step_before & umask_pre) == fx.Int32(0))
            )
            l_state_pre = lms[lms_off + fx.Int32(MIG_F_STATE)]
            # Synchronize all 4 waves after reading st[7] before tid==0 writes st[7] + 1.
            fx.barrier()

            # Fast-path early exit: non-update step (or advance-only post-step) with no in-flight migration
            # on this layer skips LPLB device entry, commit/elect/submit checks, and telemetry RMW.
            if (
                (not did_lplb_update)
                & (not post_allow_elect)
                & (l_state_pre == fx.Int32(MIG_IDLE))
            ):
                if (not is_post_step) & is_active & (tid == fx.Int32(0)):
                    st[fx.Int32(7)] = step_before + fx.Int32(1)
            else:

                # ---- Phase 1: LPLB route_state_update (only on update steps) ----
                if did_lplb_update:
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
                else:
                    if (not is_post_step) & is_active & (tid == fx.Int32(0)):
                        st[fx.Int32(7)] = step_before + fx.Int32(1)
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
                                seen_ack = fx.Int64(
                                    comm_ops.load_i64_acquire(dst_ack_ptr)
                                )
                            comm_ops.fence_system_acquire()
                            pptrs = ptr_buf_tensor(arg_peer_layer_ptrs, fx.Int64)
                            pstrides = ptr_buf_tensor(arg_peer_layer_strides, fx.Int64)
                            src_base = (layer_id * fx.Int32(ws) + src_rank) * fx.Int32(
                                4
                            )
                            dst_base = (layer_id * fx.Int32(ws) + dst_rank) * fx.Int32(
                                4
                            )
                            if (pptrs[src_base] != fx.Int64(0)) & (
                                pptrs[dst_base] != fx.Int64(0)
                            ):
                                comm_ops.fence_system_release()
                                sdma = cco.DevComm(dev_comm).sdma()
                                for k in range_constexpr(4):
                                    src_va = (
                                        pptrs[src_base + fx.Int32(k)]
                                        + fx.Int64(src_slot)
                                        * pstrides[src_base + fx.Int32(k)]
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
                                    dst_rank,
                                    fx.Int32(queue_id),
                                    coop=cco.CoopScope.THREAD,
                                )

                        lms[lms_off + fx.Int32(MIG_F_COMMIT_STEP)] = (
                            step_after + commit_delay
                        )
                        lms[lms_off + fx.Int32(MIG_F_STATE)] = fx.Int32(MIG_COPYING)
                        t1_s = memrealtime()
                        dt_s = t1_s - t0_s
                        tel[fx.Int32(TEL_SUBMIT_CALLS)] = tel[
                            fx.Int32(TEL_SUBMIT_CALLS)
                        ] + fx.Int64(1)
                        tel[fx.Int32(TEL_SUBMIT_TICKS)] = (
                            tel[fx.Int32(TEL_SUBMIT_TICKS)] + dt_s
                        )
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
                        (did_lplb_update | post_allow_elect)
                        & (l_state == fx.Int32(MIG_IDLE))
                        & (cur_inflight < max_inflight)
                        & (elect_interval >= fx.Int32(1))
                        & (
                            post_allow_elect
                            | ((step_before % elect_interval) == fx.Int32(0))
                        )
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

                            def _eplb_dec_cost(em64, sbm64):
                                pos = em64 > fx.Int64(0)
                                em_s = pos.select(em64, fx.Int64(0))
                                hbm = (sbm64 * em_s) // (em_s + fx.Int64(12))
                                return pos.select(hbm + em_s, fx.Int64(0))

                            is_decode = algo_pre == fx.Int32(LPLB_ALGO_DECODE)
                            eff_sbm_q4 = (arg_sbm_q4_override > fx.Int32(0)).select(
                                arg_sbm_q4_override, st[fx.Int32(12)]
                            )
                            sbm64 = fx.Int64(eff_sbm_q4)
                            for r in range_constexpr(ws):
                                _lds_store_i64(
                                    lds_work_i32
                                    + (fx.Int32(r) * fx.Int32(wg_size) + tid)
                                    * fx.Int32(8),
                                    fx.Int64(0),
                                )
                            fx.barrier()

                            # Pass 1: Exact LUT-aware rank loads + smooth Poisson Decode HBM cost.
                            my_raw_ema = fx.Int64(0)
                            for e in range(tid, e_log, fx.Int32(wg_size)):
                                e = fx.Int32(e)
                                em = st[ema_off + e]
                                rc = st[rcnt_off + e]
                                if (em > fx.Int32(0)) & (rc > fx.Int32(0)):
                                    em64 = fx.Int64(em)
                                    my_raw_ema = my_raw_ema + em64
                                    if rc == fx.Int32(1):
                                        p0 = st[l2p_off + e * max_rep]
                                        if p0 >= fx.Int32(0):
                                            owner = p0 // fx.Int32(epr)
                                            add_c = is_decode.select(
                                                _eplb_dec_cost(em64, sbm64), em64
                                            )
                                            addr = lds_work_i32 + (
                                                owner * fx.Int32(wg_size) + tid
                                            ) * fx.Int32(8)
                                            _lds_store_i64(
                                                addr, _lds_load_i64(addr) + add_c
                                            )
                                    else:
                                        lut_b = lut_off + e * fx.Int32(ROUTE_LUT_SLOTS)
                                        p0 = st[lut_b]
                                        p15 = st[lut_b + fx.Int32(ROUTE_LUT_SLOTS - 1)]
                                        if p0 == p15:
                                            if p0 >= fx.Int32(0):
                                                owner = p0 // fx.Int32(epr)
                                                add_c = is_decode.select(
                                                    _eplb_dec_cost(em64, sbm64), em64
                                                )
                                                addr = lds_work_i32 + (
                                                    owner * fx.Int32(wg_size) + tid
                                                ) * fx.Int32(8)
                                                _lds_store_i64(
                                                    addr, _lds_load_i64(addr) + add_c
                                                )
                                        else:
                                            if is_decode:
                                                k0 = fx.Int32(0)
                                                for s in range_constexpr(
                                                    ROUTE_LUT_SLOTS
                                                ):
                                                    k0 = k0 + (
                                                        st[lut_b + fx.Int32(s)] == p0
                                                    ).select(fx.Int32(1), fx.Int32(0))
                                                em0 = (em64 * fx.Int64(k0)) >> fx.Int64(
                                                    4
                                                )
                                                em1 = em64 - em0
                                                if (p0 >= fx.Int32(0)) & (
                                                    em0 > fx.Int64(0)
                                                ):
                                                    o0 = p0 // fx.Int32(epr)
                                                    a0 = lds_work_i32 + (
                                                        o0 * fx.Int32(wg_size) + tid
                                                    ) * fx.Int32(8)
                                                    _lds_store_i64(
                                                        a0,
                                                        _lds_load_i64(a0)
                                                        + _eplb_dec_cost(em0, sbm64),
                                                    )
                                                if (p15 >= fx.Int32(0)) & (
                                                    em1 > fx.Int64(0)
                                                ):
                                                    o1 = p15 // fx.Int32(epr)
                                                    a1 = lds_work_i32 + (
                                                        o1 * fx.Int32(wg_size) + tid
                                                    ) * fx.Int32(8)
                                                    _lds_store_i64(
                                                        a1,
                                                        _lds_load_i64(a1)
                                                        + _eplb_dec_cost(em1, sbm64),
                                                    )
                                            else:
                                                per_s = em64 >> fx.Int64(4)
                                                rem_s = em & fx.Int32(15)
                                                for s in range_constexpr(
                                                    ROUTE_LUT_SLOTS
                                                ):
                                                    ps = st[lut_b + fx.Int32(s)]
                                                    if ps >= fx.Int32(0):
                                                        ow = ps // fx.Int32(epr)
                                                        sh = per_s + (
                                                            fx.Int32(s) < rem_s
                                                        ).select(
                                                            fx.Int64(1), fx.Int64(0)
                                                        )
                                                        addr = lds_work_i32 + (
                                                            ow * fx.Int32(wg_size) + tid
                                                        ) * fx.Int32(8)
                                                        _lds_store_i64(
                                                            addr,
                                                            _lds_load_i64(addr) + sh,
                                                        )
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
                                        + (
                                            my_r * fx.Int32(wg_size)
                                            + c_start
                                            + fx.Int32(c_off)
                                        )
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
                            min_r = fx.Int32(-1)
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
                                    min_r = fx.Int32(r)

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
                                _lds_store_i32(
                                    lds_work_i32 + fx.Int32(hot_red_off), upd_streak
                                )
                            fx.barrier()
                            new_streak = _lds_load_i32(
                                lds_work_i32 + fx.Int32(hot_red_off)
                            )

                            gates_ok = (
                                ema_ok
                                & skew_ok
                                & (new_streak >= min_skew_streak)
                                & (max_r >= fx.Int32(0))
                            )
                            if gates_ok:
                                # Pass 2: Active-share hot candidate on max_r (supports Decode mega-hot split).
                                hot_e = fx.Int32(-1)
                                hot_em = fx.Int32(0)
                                hot_rc = fx.Int32(1)
                                src_pid_best = fx.Int32(-1)
                                hot_score = fx.Int32(0)
                                for e in range(tid, e_log, fx.Int32(wg_size)):
                                    e = fx.Int32(e)
                                    rc = st[rcnt_off + e]
                                    em = st[ema_off + e]
                                    if (
                                        (rc > fx.Int32(0))
                                        & (rc < max_rep)
                                        & (em > fx.Int32(0))
                                    ):
                                        s_max = fx.Int32(0)
                                        cand_src = fx.Int32(-1)
                                        if rc == fx.Int32(1):
                                            p0 = st[l2p_off + e * max_rep]
                                            if (p0 >= fx.Int32(0)) & (
                                                (p0 // fx.Int32(epr)) == max_r
                                            ):
                                                s_max = fx.Int32(ROUTE_LUT_SLOTS)
                                                cand_src = p0
                                        else:
                                            lut_b = lut_off + e * fx.Int32(
                                                ROUTE_LUT_SLOTS
                                            )
                                            p0 = st[lut_b]
                                            p15 = st[
                                                lut_b + fx.Int32(ROUTE_LUT_SLOTS - 1)
                                            ]
                                            if p0 == p15:
                                                if (p0 >= fx.Int32(0)) & (
                                                    (p0 // fx.Int32(epr)) == max_r
                                                ):
                                                    s_max = fx.Int32(ROUTE_LUT_SLOTS)
                                                    cand_src = p0
                                            else:
                                                for s in range_constexpr(
                                                    ROUTE_LUT_SLOTS
                                                ):
                                                    ps = st[lut_b + fx.Int32(s)]
                                                    if (ps >= fx.Int32(0)) & (
                                                        (ps // fx.Int32(epr)) == max_r
                                                    ):
                                                        s_max = s_max + fx.Int32(1)
                                                        if cand_src < fx.Int32(0):
                                                            cand_src = ps
                                        if s_max > fx.Int32(0):
                                            sh_max = fx.Int32(
                                                (fx.Int64(em) * fx.Int64(s_max))
                                                >> fx.Int64(4)
                                            )
                                            sh_max = (sh_max > fx.Int32(0)).select(
                                                sh_max, fx.Int32(1)
                                            )
                                            elig = fx.Int32(1)
                                            sc = sh_max
                                            if is_decode:
                                                c_max = _eplb_dec_cost(
                                                    fx.Int64(sh_max), sbm64
                                                )
                                                splittable = (
                                                    (eff_sbm_q4 > fx.Int32(0))
                                                    & (em >= (eff_sbm_q4 * fx.Int32(3)))
                                                    & (s_max >= fx.Int32(8))
                                                )
                                                elig = (
                                                    (c_max < (max_rl - min_rl))
                                                    | splittable
                                                ).select(fx.Int32(1), fx.Int32(0))
                                                sc = em
                                            if elig != fx.Int32(0):
                                                better = (
                                                    (hot_e < fx.Int32(0))
                                                    | (sc > hot_score)
                                                    | ((sc == hot_score) & (e < hot_e))
                                                )
                                                if better:
                                                    hot_e = e
                                                    hot_em = em
                                                    hot_rc = rc
                                                    src_pid_best = cand_src
                                                    hot_score = sc

                                for d in range_constexpr(6):
                                    partner = lane ^ fx.Int32(1 << (5 - d))
                                    o_e = _bperm_i32(hot_e, partner)
                                    o_em = _bperm_i32(hot_em, partner)
                                    o_rc = _bperm_i32(hot_rc, partner)
                                    o_src = _bperm_i32(src_pid_best, partner)
                                    o_sc = _bperm_i32(hot_score, partner)
                                    take = (o_e >= fx.Int32(0)) & (
                                        (hot_e < fx.Int32(0))
                                        | (o_sc > hot_score)
                                        | ((o_sc == hot_score) & (o_e < hot_e))
                                    )
                                    if take:
                                        hot_e = o_e
                                        hot_em = o_em
                                        hot_rc = o_rc
                                        src_pid_best = o_src
                                        hot_score = o_sc

                                if lane == fx.Int32(0):
                                    w_base = (
                                        lds_work_i32
                                        + fx.Int32(hot_red_off)
                                        + wave_id * fx.Int32(20)
                                    )
                                    _lds_store_i32(w_base, hot_e)
                                    _lds_store_i32(w_base + fx.Int32(4), hot_em)
                                    _lds_store_i32(w_base + fx.Int32(8), hot_rc)
                                    _lds_store_i32(w_base + fx.Int32(12), src_pid_best)
                                    _lds_store_i32(w_base + fx.Int32(16), hot_score)
                                fx.barrier()

                                hot_e = fx.Int32(-1)
                                hot_em = fx.Int32(0)
                                hot_rc = fx.Int32(1)
                                src_pid_best = fx.Int32(-1)
                                hot_score = fx.Int32(0)
                                for w in range_constexpr(num_waves):
                                    w_base = lds_work_i32 + fx.Int32(
                                        hot_red_off + w * 20
                                    )
                                    o_e = _lds_load_i32(w_base)
                                    o_em = _lds_load_i32(w_base + fx.Int32(4))
                                    o_rc = _lds_load_i32(w_base + fx.Int32(8))
                                    o_src = _lds_load_i32(w_base + fx.Int32(12))
                                    o_sc = _lds_load_i32(w_base + fx.Int32(16))
                                    if (o_e >= fx.Int32(0)) & (
                                        (hot_e < fx.Int32(0))
                                        | (o_sc > hot_score)
                                        | ((o_sc == hot_score) & (o_e < hot_e))
                                    ):
                                        hot_e = o_e
                                        hot_em = o_em
                                        hot_rc = o_rc
                                        src_pid_best = o_src
                                        hot_score = o_sc

                                vic_e = fx.Int32(-1)
                                vic_em = fx.Int32(0)
                                vic_rc = fx.Int32(2)
                                vic_pid = fx.Int32(-1)
                                vic_pos = fx.Int32(-1)
                                ratio_ok = fx.Int32(0) != fx.Int32(0)
                                is_swap = fx.Int32(0)

                                # Pass 3: Unified zero-load victim reclamation (Prefill + Decode).
                                if hot_e >= fx.Int32(0):
                                    hot_rank_mask = fx.Int32(0)
                                    h_base = l2p_off + hot_e * max_rep
                                    for j in range(fx.Int32(0), hot_rc, fx.Int32(1)):
                                        j = fx.Int32(j)
                                        hr = st[h_base + j] // fx.Int32(epr)
                                        hot_rank_mask = hot_rank_mask | (
                                            fx.Int32(1) << hr
                                        )

                                    for e in range(tid, e_log, fx.Int32(wg_size)):
                                        e = fx.Int32(e)
                                        rc = st[rcnt_off + e]
                                        if (e != hot_e) & (rc > fx.Int32(1)):
                                            em = st[ema_off + e]
                                            lut_b = lut_off + e * fx.Int32(
                                                ROUTE_LUT_SLOTS
                                            )
                                            p0_v = st[lut_b]
                                            p15_v = st[
                                                lut_b + fx.Int32(ROUTE_LUT_SLOTS - 1)
                                            ]
                                            base = l2p_off + e * max_rep
                                            cand_pid = fx.Int32(-1)
                                            cand_pos = fx.Int32(-1)
                                            cand_inact = fx.Int32(0)
                                            cand_sdr = fx.Int32(0)
                                            cand_rl = fx.Int64(0x7FFFFFFFFFFFFFFF)
                                            for j in range(
                                                fx.Int32(0), rc, fx.Int32(1)
                                            ):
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
                                                    if (
                                                        dr_rl * fx.Int64(ws)
                                                        <= total_ema
                                                    ):
                                                        s_dr = fx.Int32(0)
                                                        if p0_v == p15_v:
                                                            s_dr = (p0_v == pid).select(
                                                                fx.Int32(
                                                                    ROUTE_LUT_SLOTS
                                                                ),
                                                                fx.Int32(0),
                                                            )
                                                        else:
                                                            for s in range_constexpr(
                                                                ROUTE_LUT_SLOTS
                                                            ):
                                                                if (
                                                                    st[
                                                                        lut_b
                                                                        + fx.Int32(s)
                                                                    ]
                                                                    == pid
                                                                ):
                                                                    s_dr = (
                                                                        s_dr
                                                                        + fx.Int32(1)
                                                                    )
                                                        p_inact = (
                                                            (s_dr == fx.Int32(0))
                                                            | (em == fx.Int32(0))
                                                        ).select(
                                                            fx.Int32(1), fx.Int32(0)
                                                        )
                                                        if (
                                                            (cand_pid < fx.Int32(0))
                                                            | (p_inact > cand_inact)
                                                            | (
                                                                (p_inact == cand_inact)
                                                                & (
                                                                    (dr_rl < cand_rl)
                                                                    | (
                                                                        (
                                                                            dr_rl
                                                                            == cand_rl
                                                                        )
                                                                        & (
                                                                            pid
                                                                            < cand_pid
                                                                        )
                                                                    )
                                                                )
                                                            )
                                                        ):
                                                            cand_pid = pid
                                                            cand_pos = j
                                                            cand_inact = p_inact
                                                            cand_sdr = s_dr
                                                            cand_rl = dr_rl
                                            if cand_pid >= fx.Int32(0):
                                                sh_v = fx.Int32(
                                                    (fx.Int64(em) * fx.Int64(cand_sdr))
                                                    >> fx.Int64(4)
                                                )
                                                sh_v = (
                                                    (cand_inact == fx.Int32(0))
                                                    & (sh_v == fx.Int32(0))
                                                ).select(fx.Int32(1), sh_v)
                                                eff_v = (
                                                    cand_inact != fx.Int32(0)
                                                ).select(fx.Int32(0), sh_v)
                                                better = vic_e < fx.Int32(0)
                                                if not better:
                                                    lhs = fx.Int64(eff_v) * fx.Int64(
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
                                                    vic_em = eff_v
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
                                                if (lhs < rhs) | (
                                                    (lhs == rhs) & (o_e < vic_e)
                                                ):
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
                                        w_base = lds_work_i32 + fx.Int32(
                                            vic_red_off + w * 20
                                        )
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
                                    if (vic_e >= fx.Int32(0)) & (
                                        src_pid_best >= fx.Int32(0)
                                    ):
                                        dst_r_p = vic_pid // fx.Int32(epr)
                                        dst_rl_p = _lds_load_i64(
                                            lds_work_i32
                                            + fx.Int32(final_rloads_off)
                                            + dst_r_p * fx.Int32(8)
                                        )
                                        ok_flag = fx.Int32(1)
                                        v_l2p_chk = l2p_off + vic_e * max_rep
                                        if is_decode:
                                            splittable_h = (
                                                eff_sbm_q4 > fx.Int32(0)
                                            ) & (hot_em >= (eff_sbm_q4 * fx.Int32(3)))
                                            hot_cost_d = splittable_h.select(
                                                _eplb_dec_cost(
                                                    fx.Int64(hot_em >> fx.Int32(1)),
                                                    sbm64,
                                                ),
                                                _eplb_dec_cost(fx.Int64(hot_em), sbm64),
                                            )
                                            vic_disp_d = (vic_em > fx.Int32(0)).select(
                                                _eplb_dec_cost(fx.Int64(vic_em), sbm64),
                                                fx.Int64(0),
                                            )
                                            pred_dst_d = (
                                                dst_rl_p - vic_disp_d + hot_cost_d
                                            )
                                            if pred_dst_d >= max_rl:
                                                ok_flag = fx.Int32(0)
                                            if vic_disp_d > fx.Int64(0):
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
                                                            r_rem = p_rem // fx.Int32(
                                                                epr
                                                            )
                                                            rl_rem = _lds_load_i64(
                                                                lds_work_i32
                                                                + fx.Int32(
                                                                    final_rloads_off
                                                                )
                                                                + r_rem * fx.Int32(8)
                                                            )
                                                            rem_after = (
                                                                rl_rem
                                                                + vic_disp_d
                                                                - (
                                                                    r_rem == max_r
                                                                ).select(
                                                                    hot_cost_d,
                                                                    fx.Int64(0),
                                                                )
                                                            )
                                                            if rem_after >= max_rl:
                                                                ok_flag = fx.Int32(0)
                                            if hot_cost_d * fx.Int64(
                                                min_ratio_den
                                            ) >= vic_disp_d * fx.Int64(min_ratio_num):
                                                hyst_ok = fx.Int32(1)
                                        else:
                                            hot_add_p = fx.Int64(hot_score) // fx.Int64(
                                                2
                                            )
                                            hot_add_p = (
                                                hot_add_p > fx.Int64(0)
                                            ).select(hot_add_p, fx.Int64(1))
                                            vic_disp_p = fx.Int64(vic_em)
                                            vic_delta = (
                                                vic_disp_p > fx.Int64(0)
                                            ).select(
                                                (
                                                    vic_disp_p
                                                    + fx.Int64(vic_rc - fx.Int32(2))
                                                )
                                                // fx.Int64(vic_rc - fx.Int32(1)),
                                                fx.Int64(0),
                                            )
                                            if (
                                                dst_rl_p - vic_disp_p + hot_add_p
                                                >= max_rl
                                            ):
                                                ok_flag = fx.Int32(0)
                                            if vic_delta > fx.Int64(0):
                                                for j in range(
                                                    fx.Int32(0), vic_rc, fx.Int32(1)
                                                ):
                                                    j = fx.Int32(j)
                                                    if j != vic_pos:
                                                        p_rem = st[v_l2p_chk + j]
                                                        if p_rem >= fx.Int32(0):
                                                            r_rem = p_rem // fx.Int32(
                                                                epr
                                                            )
                                                            rl_rem = _lds_load_i64(
                                                                lds_work_i32
                                                                + fx.Int32(
                                                                    final_rloads_off
                                                                )
                                                                + r_rem * fx.Int32(8)
                                                            )
                                                            rem_after = (
                                                                rl_rem
                                                                + vic_delta
                                                                - (
                                                                    r_rem == max_r
                                                                ).select(
                                                                    hot_add_p,
                                                                    fx.Int64(0),
                                                                )
                                                            )
                                                            if rem_after >= max_rl:
                                                                ok_flag = fx.Int32(0)
                                            if fx.Int64(hot_score) * fx.Int64(
                                                min_ratio_den
                                            ) >= vic_disp_p * fx.Int64(min_ratio_num):
                                                hyst_ok = fx.Int32(1)
                                        pred_ok = ok_flag
                                    ratio_ok = (
                                        (vic_e >= fx.Int32(0))
                                        & (src_pid_best >= fx.Int32(0))
                                        & (pred_ok != fx.Int32(0))
                                        & (hyst_ok != fx.Int32(0))
                                    )

                                # Pass 3B: Zero-Downtime Pairwise Recycle-Swap when direct replication
                                # is blocked by full redundant slots on cold ranks.
                                if (
                                    (
                                        ratio_ok.select(fx.Int32(0), fx.Int32(1))
                                        != fx.Int32(0)
                                    )
                                    & (min_r >= fx.Int32(0))
                                    & (min_r != max_r)
                                ):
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

                                    for e in range(tid, e_log, fx.Int32(wg_size)):
                                        e = fx.Int32(e)
                                        rc = st[rcnt_off + e]
                                        em = st[ema_off + e]
                                        base = l2p_off + e * max_rep
                                        if rc == fx.Int32(1):
                                            p0 = st[base]
                                            if p0 >= fx.Int32(0):
                                                ow = p0 // fx.Int32(epr)
                                                if ow == min_r:
                                                    if (
                                                        (cold_e < fx.Int32(0))
                                                        | (em < cold_em)
                                                        | (
                                                            (em == cold_em)
                                                            & (e < cold_e)
                                                        )
                                                    ):
                                                        cold_e = e
                                                        cold_em = em
                                                        cold_pid = p0
                                                if (ow == max_r) & (em > fx.Int32(0)):
                                                    ok_r1 = fx.Int32(1)
                                                    if is_decode:
                                                        c_r1 = _eplb_dec_cost(
                                                            fx.Int64(em), sbm64
                                                        )
                                                        sp_r1 = (
                                                            eff_sbm_q4 > fx.Int32(0)
                                                        ) & (
                                                            em
                                                            >= (
                                                                eff_sbm_q4 * fx.Int32(3)
                                                            )
                                                        )
                                                        ok_r1 = (
                                                            (c_r1 < (max_rl - min_rl))
                                                            | sp_r1
                                                        ).select(
                                                            fx.Int32(1), fx.Int32(0)
                                                        )
                                                    if (ok_r1 != fx.Int32(0)) & (
                                                        em > best_r1_em
                                                    ):
                                                        best_r1_em = em
                                        if rc > fx.Int32(1):
                                            lut_b = lut_off + e * fx.Int32(
                                                ROUTE_LUT_SLOTS
                                            )
                                            p0_v = st[lut_b]
                                            p15_v = st[
                                                lut_b + fx.Int32(ROUTE_LUT_SLOTS - 1)
                                            ]
                                            for j in range(
                                                fx.Int32(0), rc, fx.Int32(1)
                                            ):
                                                j = fx.Int32(j)
                                                pid = st[base + j]
                                                if (pid >= fx.Int32(0)) & (
                                                    (pid // fx.Int32(epr)) == max_r
                                                ):
                                                    s_m = fx.Int32(0)
                                                    if p0_v == p15_v:
                                                        s_m = (p0_v == pid).select(
                                                            fx.Int32(ROUTE_LUT_SLOTS),
                                                            fx.Int32(0),
                                                        )
                                                    else:
                                                        for s in range_constexpr(
                                                            ROUTE_LUT_SLOTS
                                                        ):
                                                            if (
                                                                st[lut_b + fx.Int32(s)]
                                                                == pid
                                                            ):
                                                                s_m = s_m + fx.Int32(1)
                                                    inact_v = (
                                                        (s_m == fx.Int32(0))
                                                        | (em == fx.Int32(0))
                                                    ).select(fx.Int32(1), fx.Int32(0))
                                                    rem_ok = fx.Int32(1)
                                                    if inact_v == fx.Int32(0):
                                                        sh_m = fx.Int32(
                                                            (
                                                                fx.Int64(em)
                                                                * fx.Int64(s_m)
                                                            )
                                                            >> fx.Int64(4)
                                                        )
                                                        sh_m = (
                                                            sh_m > fx.Int32(0)
                                                        ).select(sh_m, fx.Int32(1))
                                                        add_r = is_decode.select(
                                                            _eplb_dec_cost(
                                                                fx.Int64(sh_m), sbm64
                                                            ),
                                                            fx.Int64(sh_m)
                                                            // fx.Int64(
                                                                rc - fx.Int32(1)
                                                            ),
                                                        )
                                                        for j2 in range(
                                                            fx.Int32(0), rc, fx.Int32(1)
                                                        ):
                                                            j2 = fx.Int32(j2)
                                                            if j2 != j:
                                                                pr = st[base + j2]
                                                                if pr >= fx.Int32(0):
                                                                    rr = pr // fx.Int32(
                                                                        epr
                                                                    )
                                                                    rlr = _lds_load_i64(
                                                                        lds_work_i32
                                                                        + fx.Int32(
                                                                            final_rloads_off
                                                                        )
                                                                        + rr
                                                                        * fx.Int32(8)
                                                                    )
                                                                    if (
                                                                        rlr + add_r
                                                                        >= max_rl
                                                                    ):
                                                                        rem_ok = (
                                                                            fx.Int32(0)
                                                                        )
                                                    if rem_ok != fx.Int32(0):
                                                        better_vm = (
                                                            (vm_e < fx.Int32(0))
                                                            | (inact_v > vm_inact)
                                                            | (
                                                                (inact_v == vm_inact)
                                                                & (
                                                                    (em < vm_em)
                                                                    | (
                                                                        (em == vm_em)
                                                                        & (e < vm_e)
                                                                    )
                                                                )
                                                            )
                                                        )
                                                        if better_vm:
                                                            vm_e = e
                                                            vm_inact = inact_v
                                                            vm_em = em
                                                            vm_rc = rc
                                                            vm_pid = pid
                                                            vm_pos = j

                                    for d in range_constexpr(6):
                                        partner = lane ^ fx.Int32(1 << (5 - d))
                                        ov_e = _bperm_i32(vm_e, partner)
                                        ov_in = _bperm_i32(vm_inact, partner)
                                        ov_em = _bperm_i32(vm_em, partner)
                                        ov_rc = _bperm_i32(vm_rc, partner)
                                        ov_pid = _bperm_i32(vm_pid, partner)
                                        ov_pos = _bperm_i32(vm_pos, partner)
                                        if (ov_e >= fx.Int32(0)) & (
                                            (vm_e < fx.Int32(0))
                                            | (ov_in > vm_inact)
                                            | (
                                                (ov_in == vm_inact)
                                                & (
                                                    (ov_em < vm_em)
                                                    | ((ov_em == vm_em) & (ov_e < vm_e))
                                                )
                                            )
                                        ):
                                            vm_e = ov_e
                                            vm_inact = ov_in
                                            vm_em = ov_em
                                            vm_rc = ov_rc
                                            vm_pid = ov_pid
                                            vm_pos = ov_pos

                                        oc_e = _bperm_i32(cold_e, partner)
                                        oc_em = _bperm_i32(cold_em, partner)
                                        oc_pid = _bperm_i32(cold_pid, partner)
                                        if (oc_e >= fx.Int32(0)) & (
                                            (cold_e < fx.Int32(0))
                                            | (oc_em < cold_em)
                                            | ((oc_em == cold_em) & (oc_e < cold_e))
                                        ):
                                            cold_e = oc_e
                                            cold_em = oc_em
                                            cold_pid = oc_pid

                                        or1 = _bperm_i32(best_r1_em, partner)
                                        best_r1_em = (or1 > best_r1_em).select(
                                            or1, best_r1_em
                                        )

                                    if lane == fx.Int32(0):
                                        wb1 = (
                                            lds_work_i32
                                            + fx.Int32(vic_red_off)
                                            + wave_id * fx.Int32(24)
                                        )
                                        _lds_store_i32(wb1, vm_e)
                                        _lds_store_i32(wb1 + fx.Int32(4), vm_inact)
                                        _lds_store_i32(wb1 + fx.Int32(8), vm_em)
                                        _lds_store_i32(wb1 + fx.Int32(12), vm_rc)
                                        _lds_store_i32(wb1 + fx.Int32(16), vm_pid)
                                        _lds_store_i32(wb1 + fx.Int32(20), vm_pos)

                                        wb2 = (
                                            lds_work_i32
                                            + fx.Int32(hot_red_off)
                                            + wave_id * fx.Int32(16)
                                        )
                                        _lds_store_i32(wb2, cold_e)
                                        _lds_store_i32(wb2 + fx.Int32(4), cold_em)
                                        _lds_store_i32(wb2 + fx.Int32(8), cold_pid)
                                        _lds_store_i32(wb2 + fx.Int32(12), best_r1_em)
                                    fx.barrier()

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
                                    for w in range_constexpr(num_waves):
                                        wb1 = lds_work_i32 + fx.Int32(
                                            vic_red_off + w * 24
                                        )
                                        ov_e = _lds_load_i32(wb1)
                                        ov_in = _lds_load_i32(wb1 + fx.Int32(4))
                                        ov_em = _lds_load_i32(wb1 + fx.Int32(8))
                                        ov_rc = _lds_load_i32(wb1 + fx.Int32(12))
                                        ov_pid = _lds_load_i32(wb1 + fx.Int32(16))
                                        ov_pos = _lds_load_i32(wb1 + fx.Int32(20))
                                        if (ov_e >= fx.Int32(0)) & (
                                            (vm_e < fx.Int32(0))
                                            | (ov_in > vm_inact)
                                            | (
                                                (ov_in == vm_inact)
                                                & (
                                                    (ov_em < vm_em)
                                                    | ((ov_em == vm_em) & (ov_e < vm_e))
                                                )
                                            )
                                        ):
                                            vm_e = ov_e
                                            vm_inact = ov_in
                                            vm_em = ov_em
                                            vm_rc = ov_rc
                                            vm_pid = ov_pid
                                            vm_pos = ov_pos

                                        wb2 = lds_work_i32 + fx.Int32(
                                            hot_red_off + w * 16
                                        )
                                        oc_e = _lds_load_i32(wb2)
                                        oc_em = _lds_load_i32(wb2 + fx.Int32(4))
                                        oc_pid = _lds_load_i32(wb2 + fx.Int32(8))
                                        or1 = _lds_load_i32(wb2 + fx.Int32(12))
                                        if (oc_e >= fx.Int32(0)) & (
                                            (cold_e < fx.Int32(0))
                                            | (oc_em < cold_em)
                                            | ((oc_em == cold_em) & (oc_e < cold_e))
                                        ):
                                            cold_e = oc_e
                                            cold_em = oc_em
                                            cold_pid = oc_pid
                                        best_r1_em = (or1 > best_r1_em).select(
                                            or1, best_r1_em
                                        )

                                    cold_denom = (cold_em > fx.Int32(0)).select(
                                        cold_em, fx.Int32(1)
                                    )
                                    swap_ok = (
                                        (vm_e >= fx.Int32(0))
                                        & (cold_e >= fx.Int32(0))
                                        & (cold_e != vm_e)
                                        & (best_r1_em > fx.Int32(0))
                                        & (
                                            fx.Int64(best_r1_em)
                                            * fx.Int64(min_ratio_den)
                                            >= fx.Int64(cold_denom)
                                            * fx.Int64(min_ratio_num)
                                        )
                                    )
                                    if swap_ok:
                                        hot_e = cold_e
                                        src_pid_best = cold_pid
                                        vic_e = vm_e
                                        vic_rc = vm_rc
                                        vic_pid = vm_pid
                                        vic_pos = vm_pos
                                        ratio_ok = fx.Int32(1) == fx.Int32(1)
                                        is_swap = fx.Int32(1)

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

                                        lsig[layer_id] = new_sig
                                        new_seq = ms[fx.Int32(MIG_F_SEQ)] + fx.Int32(1)
                                        ms[fx.Int32(MIG_F_SEQ)] = new_seq
                                        lms[lms_off + fx.Int32(MIG_F_SEQ)] = new_seq
                                        lms[lms_off + fx.Int32(MIG_F_LAYER_ID)] = (
                                            layer_id
                                        )
                                        lms[lms_off + fx.Int32(MIG_F_HOT_LOGICAL)] = (
                                            hot_e
                                        )
                                        lms[lms_off + fx.Int32(MIG_F_SRC_RANK)] = (
                                            src_rank
                                        )
                                        lms[lms_off + fx.Int32(MIG_F_SRC_SLOT)] = (
                                            src_slot
                                        )
                                        lms[lms_off + fx.Int32(MIG_F_DST_RANK)] = (
                                            dst_rank
                                        )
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
                                        lms[
                                            lms_off + fx.Int32(MIG_F_VICTIM_LOGICAL)
                                        ] = vic_e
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
                                        eff_cd = (is_swap != fx.Int32(0)).select(
                                            commit_delay + fx.Int32(1), cooldown_steps
                                        )
                                        lg[lg_base] = fx.Int32(0)
                                        lg[lg_base + fx.Int32(1)] = step_after + eff_cd
                                        ms[fx.Int32(MIG_F_SKEW_STREAK)] = fx.Int32(0)
                                        ms[fx.Int32(MIG_F_COOLDOWN_UNTIL)] = (
                                            step_after + eff_cd
                                        )
                                        tel[fx.Int32(TEL_ELECTIONS_OK)] = tel[
                                            fx.Int32(TEL_ELECTIONS_OK)
                                        ] + fx.Int64(1)
                                        if is_swap != fx.Int32(0):
                                            tel[fx.Int32(TEL_SWAPS)] = tel[
                                                fx.Int32(TEL_SWAPS)
                                            ] + fx.Int64(1)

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
                                                    comm_ops.load_i64_acquire(
                                                        dst_ack_ptr_e
                                                    )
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
                                            ) * fx.Int32(n_reg)
                                            dst_base_e = (
                                                layer_id * fx.Int32(ws) + dst_rank
                                            ) * fx.Int32(n_reg)
                                            if (pptrs_e[src_base_e] != fx.Int64(0)) & (
                                                pptrs_e[dst_base_e] != fx.Int64(0)
                                            ):
                                                comm_ops.fence_system_release()
                                                sdma_e = cco.DevComm(dev_comm).sdma()
                                                for k in range_constexpr(n_reg):
                                                    src_va_e = (
                                                        pptrs_e[
                                                            src_base_e + fx.Int32(k)
                                                        ]
                                                        + fx.Int64(src_slot)
                                                        * pstrides_e[
                                                            src_base_e + fx.Int32(k)
                                                        ]
                                                    )
                                                    dst_va_e = (
                                                        pptrs_e[
                                                            dst_base_e + fx.Int32(k)
                                                        ]
                                                        + fx.Int64(victim_slot)
                                                        * pstrides_e[
                                                            dst_base_e + fx.Int32(k)
                                                        ]
                                                    )
                                                    if const_expr(k < n_reg - 1):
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
                                        infl[fx.Int32(0)] = infl[
                                            fx.Int32(0)
                                        ] + fx.Int32(1)
                                        ms[fx.Int32(MIG_F_STATE)] = fx.Int32(
                                            MIG_COPYING
                                        )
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
                                            tel[fx.Int32(TEL_SUBMIT_ACTIVE_TICKS)]
                                            + dt_es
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
        arg_route_in_ids: fx.Int64,
        arg_route_out_ids: fx.Int64,
        arg_route_state_cur: fx.Int64,
        route_n_total: fx.Int32,
        route_topk: fx.Int32,
        grid_x: fx.Int32,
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
            arg_route_in_ids,
            arg_route_out_ids,
            arg_route_state_cur,
            route_n_total,
            route_topk,
        ).launch(grid=(grid_x, 1, 1), block=(wg_size, 1, 1), stream=stream)

    return launch


class AsyncExpertMigrator:
    """Asynchronous GPU-initiated zero-staging direct HIP IPC SDMA hot-expert migrator.

    Runs inside a single 1-WG fused GPU kernel (:meth:`launch_fused_step`) alongside
    ``MegaMoeOp``'s LPLB ``route_state_update`` on the forward stream, using a dedicated
    CCO SDMA queue (default ``queue_id=2``, isolated from dispatch/combine) and direct
    HIP IPC writes from source expert weights straight into destination live weight slots
    (0 MiB staging VRAM, 0 host scheduling logic, full CUDA Graph compatibility, and
    bounded per-layer concurrency via ``max_inflight``).

    **Important:**
    1. CCO freezes ``sdma_num_queue`` on the first ``comm.create_dev_comm`` call that
       asks for SDMA queues. Initialize ``AsyncExpertMigrator`` (or create a dev_comm
       with ``sdma_queue_count >= queue_id + 1``) BEFORE ``MegaMoeOp`` freezes queues at 2.
    2. **Collective ordering:** :meth:`register_layer`, :meth:`set_policy`, :meth:`drain`,
       and ``MegaMoeOp(..., migrator=mig, layer_id=lid)`` are collective across all EP
       ranks. Pass the same forward ``stream`` to :meth:`set_policy` (and
       :func:`set_lplb_policy`) at the exact same forward call index on every rank so
       ranks always elect identically.
    """

    def __init__(
        self,
        comm,
        *,
        world_size: int,
        epr: int,
        num_layers: int,
        expert_byte_sizes: Sequence[int],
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
        if len(sizes) < 1 or any(s <= 0 for s in sizes):
            raise ValueError(
                f"expert_byte_sizes must be a non-empty sequence of positive ints, got {expert_byte_sizes!r}"
            )

        self.comm = comm
        self.rank = int(comm.rank)
        self.world_size = int(world_size)
        self.epr = int(epr)
        self.num_layers = int(num_layers)
        self.expert_byte_sizes: tuple[int, ...] = sizes
        self.num_regions: int = len(sizes)
        self.queue_id = int(queue_id)
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if device is None
            else torch.device(device)
        )
        self._closed = False
        self.direct_ipc = True
        self.window_bytes = 0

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

        # Zero-staging direct HIP IPC metadata buffer: 320 B for 4-region handle exchange
        # + 64 B aligned epoch-tagged drain_ack slot (0 MiB staging VRAM).
        self._ipc_opened: dict[tuple[int, bytes], int] = {}
        self._ipc_meta_mem = comm.alloc_mem(self.num_regions * _IPC_META_REC_BYTES + 64)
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
            [p + self.num_regions * _IPC_META_REC_BYTES for p in self._ipc_meta_peers],
            dtype=torch.int64,
            device=self.device,
        )

        # GPU FSM state, per-layer concurrent direct-IPC FSM state, per-(src, dst)
        # monotonic signal table, and peer layer pointer tables.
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
        self.layer_gate_state = torch.zeros(
            (self.num_layers, 2), dtype=torch.int32, device=self.device
        )
        self.telemetry = torch.zeros(
            (TEL_WORDS,), dtype=torch.int64, device=self.device
        )
        self.decode_primary_ptrs = torch.zeros(
            (self.num_layers,), dtype=torch.int64, device=self.device
        )
        self.policy_cfg = torch.zeros(
            (CFG_WORDS,), dtype=torch.int32, device=self.device
        )
        self._policy_cfg_host: list[int] = [0] * CFG_WORDS
        self._fused_kernels: dict[tuple[int, bool], object] = {}
        self._registered_layers: set[int] = set()
        self._registered_ptrs: dict[int, tuple[int, ...]] = {}
        self._registered_tensors: dict[int, tuple[torch.Tensor, ...]] = {}
        self._aux_stream: torch.cuda.Stream | None = None
        self._aux_pending: bool = False
        self._aux_last_lid: int = -1
        self._max_registered_lid: int = -1
        self._aux_fork_events: list[torch.cuda.Event] = []
        self._aux_done_events: list[torch.cuda.Event] = []
        self._defer_to_next_route: bool = False
        self._pending_fused: tuple | None = None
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
        )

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
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Hot-swap GPU-side EPLB election/commit policy parameters with zero recompilation.

        Collective across all EP ranks: every rank must invoke this with identical values
        at the exact same forward call index and ordered on the forward ``stream`` (default:
        current stream) so ranks never diverge on election or drain_ack.
        """
        self._check_open()
        cfg = list(self._policy_cfg_host)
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
            (CFG_MAX_INFLIGHT, max_inflight),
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
        self._policy_cfg_host = cfg
        st = self._stream(stream)
        self.flush_pending_fused(st)
        self.join_aux_stream(st)
        with torch.cuda.stream(st):
            self.policy_cfg.copy_(
                torch.tensor(cfg, dtype=torch.int32, device=self.device)
            )

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("AsyncExpertMigrator has been closed")

    def _stream(self, stream: torch.cuda.Stream | None) -> torch.cuda.Stream:
        return torch.cuda.current_stream(self.device) if stream is None else stream

    def set_aux_stream(self, aux_stream: torch.cuda.Stream | None) -> None:
        """Enable or disable race-free aux-stream overlap for ``launch_fused_step``.

        When enabled, non-final layers (``layer_id < num_layers - 1``) fork the fused
        LPLB+EPLB kernel onto ``aux_stream`` after ``MegaMoeOp`` completes, overlapping
        it with the next layer's Attention/Norm/QKV while ``join_aux_stream`` enforces
        hardware ordering before the next ``MegaMoeOp`` touches shared epoch/phys_cnt
        buffers. The final layer runs inline on the main stream so CUDA Graph capture
        always terminates with all forked branches joined.
        """
        self._check_open()
        if self._aux_pending:
            self.join_aux_stream()
        self._aux_stream = aux_stream
        if aux_stream is not None and len(self._aux_fork_events) < self.num_layers:
            self._aux_fork_events = [torch.cuda.Event() for _ in range(self.num_layers)]
            self._aux_done_events = [torch.cuda.Event() for _ in range(self.num_layers)]

    def join_aux_stream(self, stream: torch.cuda.Stream | None = None) -> None:
        """Wait on ``stream`` for any pending aux-stream fused EPLB step to complete."""
        if (
            self._aux_stream is not None
            and self._aux_pending
            and self._aux_last_lid >= 0
        ):
            st = self._stream(stream)
            st.wait_event(self._aux_done_events[self._aux_last_lid])
            self._aux_pending = False

    def set_defer_to_next_route(self, enabled: bool = True) -> None:
        """Enable pure single-stream 1-launch ``route(L) + fused(L-1)`` fusion.

        Defers non-final layer ``L-1``'s fused LPLB+EPLB work and executes it as ``WG 0``
        in parallel with ``WG 1..G`` running ``fast_eplb_route(L)`` inside a single
        single-stream kernel launch — eliminating 56 launches and 56 drain bubbles per
        step with zero cross-stream events, compatible with full and piecewise CUDA Graphs.
        """
        self._check_open()
        if self._pending_fused is not None:
            self.flush_pending_fused()
        if enabled and self._aux_stream is not None:
            self.set_aux_stream(None)
        self._defer_to_next_route = bool(enabled)

    def has_pending_fused(self) -> bool:
        return self._pending_fused is not None

    def flush_pending_fused(self, stream: torch.cuda.Stream | None = None) -> None:
        """Execute any deferred previous-layer fused LPLB+EPLB step standalone."""
        if self._pending_fused is None:
            return
        pending = self._pending_fused
        self._pending_fused = None
        (
            rs_prev,
            lid_prev,
            p2p_ptr,
            exp_ptr,
            stride,
            slot_direct,
            algo_ov,
            sbm_ov,
            n_passes,
        ) = pending
        self._launch_fused_raw(
            rs_prev,
            layer_id=lid_prev,
            p2p_phys_cnt_ptr=p2p_ptr,
            expected_ptr=exp_ptr,
            phys_cnt_stride=stride,
            slot_direct=slot_direct,
            algo_override=algo_ov,
            sbm_q4_override=sbm_ov,
            num_passes=n_passes,
            route_in_ptr=0,
            route_out_ptr=0,
            route_state_cur_ptr=0,
            route_n_total=0,
            route_topk=1,
            grid_x=1,
            stream=stream,
        )

    def launch_fused_with_route(
        self,
        logical_ids: torch.Tensor,
        cur_route_state: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """Single-launch kernel executing deferred ``_fused_direct(L-1)`` (WG 0) in
        parallel with ``fast_eplb_route(L)`` (WG 1..G) on one stream."""
        if (
            logical_ids.ndim != 2
            or logical_ids.dtype != torch.int32
            or not logical_ids.is_contiguous()
        ):
            raise ValueError("logical_ids must be a contiguous 2D int32 tensor [T, K]")
        if out is None:
            out = torch.empty_like(logical_ids)
        tokens, topk = int(logical_ids.shape[0]), int(logical_ids.shape[1])
        n_total = tokens * topk
        if self._pending_fused is None:
            from .route_state import fast_eplb_route

            return fast_eplb_route(
                logical_ids, cur_route_state, rank=self.rank, out=out, stream=stream
            )
        pending = self._pending_fused
        self._pending_fused = None
        (
            rs_prev,
            lid_prev,
            p2p_ptr,
            exp_ptr,
            stride,
            slot_direct,
            algo_ov,
            sbm_ov,
            n_passes,
        ) = pending
        route_wgs = (n_total + 255) // 256 if n_total > 0 else 0
        self._launch_fused_raw(
            rs_prev,
            layer_id=lid_prev,
            p2p_phys_cnt_ptr=p2p_ptr,
            expected_ptr=exp_ptr,
            phys_cnt_stride=stride,
            slot_direct=slot_direct,
            algo_override=algo_ov,
            sbm_q4_override=sbm_ov,
            num_passes=n_passes,
            route_in_ptr=logical_ids.data_ptr() if n_total > 0 else 0,
            route_out_ptr=out.data_ptr() if n_total > 0 else 0,
            route_state_cur_ptr=cur_route_state.data_ptr() if n_total > 0 else 0,
            route_n_total=n_total,
            route_topk=max(topk, 1),
            grid_x=1 + route_wgs,
            stream=stream,
        )
        return out

    def validate_layer_id(self, layer_id: int) -> int:
        """Validate ``layer_id`` is in range and registered."""
        lid = int(layer_id)
        if lid < 0 or lid >= self.num_layers:
            raise ValueError(f"layer_id {lid} out of range [0, {self.num_layers})")
        if lid not in self._registered_layers:
            raise ValueError(
                f"layer_id {lid} is not registered with AsyncExpertMigrator; "
                "call register_layer(layer_id, ...) first"
            )
        return lid

    def validate_layer_weights(self, layer_id: int, expert_weights) -> int:
        """Validate ``layer_id`` is registered and matches ``expert_weights`` pointers."""
        lid = self.validate_layer_id(layer_id)
        if hasattr(expert_weights, "w1") and hasattr(expert_weights, "w2"):
            if self.num_regions == 2:
                got = (
                    int(expert_weights.w1.data_ptr()),
                    int(expert_weights.w2.data_ptr()),
                )
            else:
                got = (
                    int(expert_weights.w1.data_ptr()),
                    int(expert_weights.w1_scale.data_ptr()),
                    int(expert_weights.w2.data_ptr()),
                    int(expert_weights.w2_scale.data_ptr()),
                )
        elif isinstance(expert_weights, (tuple, list)):
            got = tuple(int(t.data_ptr()) for t in expert_weights)
        else:
            raise TypeError(
                f"unsupported expert_weights type {type(expert_weights).__name__}"
            )
        expected = self._registered_ptrs[lid]
        if got != expected:
            raise ValueError(
                f"expert_weights pointers for layer_id={lid} do not match the tensors "
                f"registered via register_layer({lid}, ...); pass the matching layer_id "
                "or re-register the layer"
            )
        return lid

    def drain(
        self,
        layer_id: int | None = None,
        *,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Drain any in-flight SDMA weight migrations before mutating placement,
        re-registering a layer, or closing the migrator.

        Collective when any migration is in flight: waits for all pending outbound and
        inbound SDMA transfers on ``queue_id``, invalidates in-flight FSM slots so no
        stale migration can commit later, and synchronizes ``stream``.
        """
        import flydsl.expr as fx

        if self._closed:
            return
        if layer_id is not None:
            lid = int(layer_id)
            if lid < 0 or lid >= self.num_layers:
                raise ValueError(f"layer_id {lid} out of range [0, {self.num_layers})")
        st = self._stream(stream)
        self.flush_pending_fused(st)
        self.join_aux_stream(st)
        st.synchronize()

        if layer_id is not None:
            has_inflight = (
                int(self.layer_mig_state[lid, MIG_F_STATE].item()) != MIG_IDLE
            )
        else:
            has_inflight = (
                int(self.inflight_state[0].item()) > 0
                or int(self.mig_state[MIG_F_STATE].item()) != MIG_IDLE
                or bool((self.layer_mig_state[:, MIG_F_STATE] != MIG_IDLE).any().item())
            )
        if not has_inflight:
            return

        exe = _build_drain_sdma_kernel(self.rank, self.world_size, self.queue_id)
        _run_compiled(
            exe,
            fx.Int64(self.weight_dev_comm.ptr),
            fx.Int64(self.sig_counts.data_ptr()),
            fx.Stream(st.cuda_stream),
        )
        with torch.cuda.stream(st):
            if layer_id is not None:
                self.layer_mig_state[lid].zero_()
                self.layer_mig_sig[lid].zero_()
                rem = int(
                    (self.layer_mig_state[:, MIG_F_STATE] != MIG_IDLE).sum().item()
                )
                self.inflight_state[0] = rem
                if int(self.mig_state[MIG_F_LAYER_ID].item()) == lid:
                    self.mig_state[MIG_F_STATE] = MIG_IDLE
            else:
                self.layer_mig_state.zero_()
                self.layer_mig_sig.zero_()
                self.inflight_state.zero_()
                self.mig_state.zero_()
        st.synchronize()
        self.comm.barrier()

    def register_layer(
        self,
        layer_id: int,
        *weights: torch.Tensor | Sequence[torch.Tensor],
        w1: torch.Tensor | None = None,
        w1_scale: torch.Tensor | None = None,
        w2: torch.Tensor | None = None,
        w2_scale: torch.Tensor | None = None,
        tensors: Sequence[torch.Tensor] | None = None,
        decode_primary: torch.Tensor | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Register local PyTorch weight tensors for ``layer_id`` and exchange HIP IPC handles.

        Accepts either positional tensors matching ``expert_byte_sizes`` (e.g.
        ``(w1, w1_scale, w2, w2_scale)`` or ``(w1, w2)``), a single sequence
        ``[w1, w2, ...]`` / ``tensors=[...]``, or keyword args ``w1=...``.

        Collective across all EP ranks. If ``layer_id`` was already registered, any
        in-flight migration for that layer is drained first. Keeps references to the
        registered tensors until replaced or :meth:`close` is called.
        """
        self._check_open()
        lid = int(layer_id)
        if lid < 0 or lid >= self.num_layers:
            raise ValueError(f"layer_id {lid} out of range [0, {self.num_layers})")

        if lid in self._registered_layers:
            self.drain(layer_id=lid, stream=stream)

        if tensors is not None:
            reg_tensors = tuple(tensors)
        elif len(weights) == 1 and isinstance(weights[0], (tuple, list)):
            reg_tensors = tuple(weights[0])
        elif len(weights) > 0:
            reg_tensors = tuple(weights)  # type: ignore[arg-type]
        else:
            reg_tensors = tuple(
                t for t in (w1, w1_scale, w2, w2_scale) if t is not None
            )

        if len(reg_tensors) != self.num_regions:
            raise ValueError(
                f"register_layer({lid}) expected {self.num_regions} tensor(s) matching "
                f"expert_byte_sizes, got {len(reg_tensors)}"
            )

        ptrs: list[int] = []
        strides: list[int] = []
        for idx, (t, expected_bytes) in enumerate(
            zip(reg_tensors, self.expert_byte_sizes)
        ):
            name = f"region[{idx}]"
            if not isinstance(t, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got {type(t).__name__}"
                )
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
            ptrs.append(int(t.data_ptr()))
            strides.append(expected_bytes)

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
        dp_va = 0 if decode_primary is None else int(decode_primary.data_ptr())
        self.decode_primary_ptrs[lid] = dp_va
        self._registered_layers.add(lid)
        if lid > self._max_registered_lid:
            self._max_registered_lid = lid
        self._registered_ptrs[lid] = tuple(ptrs)
        self._registered_tensors[lid] = (
            reg_tensors if decode_primary is None else (*reg_tensors, decode_primary)
        )

    def _get_fused_kernel(self, phys_cnt_stride: int, slot_direct: bool):
        key = (int(phys_cnt_stride), bool(slot_direct))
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
        scratch_lms = torch.zeros(
            (self.num_layers, MIG_STATE_WORDS), dtype=torch.int32, device=self.device
        )
        scratch_lms[:, MIG_F_STATE] = -1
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
        exe = self._get_fused_kernel(phys_cnt_stride, slot_direct)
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
            fx.Int64(0),
            fx.Int64(0),
            fx.Int64(0),
            fx.Int32(0),
            fx.Int32(1),
            fx.Int32(1),
            fx.Stream(st.cuda_stream),
        )

    def warmup_post_step(self, stream: torch.cuda.Stream | None = None) -> None:
        """Pre-compile the post-step EPLB-only kernel (zero LPLB, outside CUDA Graphs)."""
        self.warmup_fused(
            phys_cnt_stride=0,
            slot_direct=False,
            p2p_phys_cnt_ptr=0,
            expected_ptr=0,
            stream=stream,
        )

    def step_layer(
        self,
        route_state: torch.Tensor,
        *,
        layer_id: int,
        allow_elect: bool = True,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Run one post-step Async SDMA EPLB tick outside CUDA Graphs (zero CG overhead).

        Intended for Decode workloads where the CUDA Graph runs only lightweight
        ``fast_eplb_route`` + ``route_state_update`` (no migrator kernel inside CG) and a
        3-stage post-step loop advances ``k`` layers per step (commit -> submit -> elect).
        """
        self._check_open()
        lid = self.validate_layer_id(layer_id)
        self._launch_fused_raw(
            route_state,
            layer_id=lid,
            p2p_phys_cnt_ptr=0,
            expected_ptr=0,
            phys_cnt_stride=0,
            slot_direct=False,
            algo_override=-1,
            sbm_q4_override=0,
            num_passes=0 if allow_elect else -1,
            route_in_ptr=0,
            route_out_ptr=0,
            route_state_cur_ptr=0,
            route_n_total=0,
            route_topk=1,
            grid_x=1,
            stream=stream,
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

        self._check_open()
        lid = self.validate_layer_id(layer_id)
        last_lid = (
            self._max_registered_lid
            if self._max_registered_lid >= 0
            else (self.num_layers - 1)
        )
        if self._defer_to_next_route and last_lid > 0 and lid < last_lid:
            if self._pending_fused is not None:
                self.flush_pending_fused(stream)
            self._pending_fused = (
                route_state,
                lid,
                p2p_phys_cnt_ptr,
                expected_ptr,
                phys_cnt_stride,
                slot_direct,
                int(algo_override),
                int(sbm_q4_override),
                int(num_passes),
            )
            return
        if self._pending_fused is not None:
            self.flush_pending_fused(stream)
        self._launch_fused_raw(
            route_state,
            layer_id=lid,
            p2p_phys_cnt_ptr=p2p_phys_cnt_ptr,
            expected_ptr=expected_ptr,
            phys_cnt_stride=phys_cnt_stride,
            slot_direct=slot_direct,
            algo_override=int(algo_override),
            sbm_q4_override=int(sbm_q4_override),
            num_passes=int(num_passes),
            route_in_ptr=0,
            route_out_ptr=0,
            route_state_cur_ptr=0,
            route_n_total=0,
            route_topk=1,
            grid_x=1,
            stream=stream,
        )

    def _launch_fused_raw(
        self,
        route_state: torch.Tensor,
        *,
        layer_id: int,
        p2p_phys_cnt_ptr: int,
        expected_ptr: int,
        phys_cnt_stride: int,
        slot_direct: bool,
        algo_override: int,
        sbm_q4_override: int,
        num_passes: int,
        route_in_ptr: int,
        route_out_ptr: int,
        route_state_cur_ptr: int,
        route_n_total: int,
        route_topk: int,
        grid_x: int,
        stream: torch.cuda.Stream | None,
    ) -> None:
        import flydsl.expr as fx

        from ._vendor.tensor_shim import _run_compiled

        st = self._stream(stream)
        last_lid = (
            self._max_registered_lid
            if self._max_registered_lid >= 0
            else (self.num_layers - 1)
        )
        use_aux = (
            self._aux_stream is not None
            and route_n_total == 0
            and last_lid > 0
            and layer_id < last_lid
        )
        run_st = st
        if use_aux:
            assert self._aux_stream is not None
            fork_ev = self._aux_fork_events[layer_id]
            fork_ev.record(st)
            self._aux_stream.wait_event(fork_ev)
            run_st = self._aux_stream
        exe = self._get_fused_kernel(phys_cnt_stride, slot_direct)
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
            fx.Int32(layer_id),
            fx.Int32(int(algo_override)),
            fx.Int32(int(sbm_q4_override)),
            fx.Int32(int(num_passes)),
            fx.Int64(route_in_ptr),
            fx.Int64(route_out_ptr),
            fx.Int64(route_state_cur_ptr),
            fx.Int32(int(route_n_total)),
            fx.Int32(int(route_topk)),
            fx.Int32(int(grid_x)),
            fx.Stream(run_st.cuda_stream),
        )
        if use_aux:
            assert self._aux_stream is not None
            self._aux_done_events[layer_id].record(self._aux_stream)
            self._aux_last_lid = layer_id
            self._aux_pending = True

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
            "recycle_swaps": int(t[TEL_SWAPS]),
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
        """Drain any in-flight migrations, unmap peer IPC handles, and release CCO resources."""
        if self._closed:
            return
        self.drain()
        self._closed = True
        self._registered_tensors.clear()
        self._registered_ptrs.clear()
        self._registered_layers.clear()
        for base_va in self._ipc_opened.values():
            _hip_ipc_close(base_va)
        self._ipc_opened.clear()
        for attr in (
            "_ipc_meta_win",
            "_ipc_meta_mem",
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
