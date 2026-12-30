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
"""FlyDSL intranode device kernels for the cco-LSA dispatch/combine op.

All kernels here are single-node (cco-LSA P2P over the flat symmetric VA);
internode (RDMA) kernels would live in a separate internode_kernels.py.

Merged factories: dispatch (+scales/replay), combine (gather + scatter/quant),
StdMoE convert (ConvertDispatchOutput/CombineInput), and local expert count.
Each is a compile-time-parameterised @flyc.jit factory; peer addressing goes
through cco.Window(handle).lsa_ptr(pe, off).

Recurring conventions used throughout:
  * `window.lsa_ptr(pe, off)` -> address of peer `pe`'s copy of arena region `off`.
  * `rsrc_*` = a buffer resource descriptor (create_buffer_resource_from_addr).
  * `safe_*` = a value that is the real one on live lanes but a harmless
    in-bounds fallback (0 / self-rank) on dropped lanes, so invalid (duplicate
    or overflow) slots never issue an out-of-bounds load/store.
  * "sentinel" = the dropped-slot marker in tok_map: a (src_tok, k) whose dest
    encodes PE == npes (>= any real PE), telling combine to skip it.
  * "tis" = the per-peer "recv slot -> source token" reverse map; dispatch
    stores the global source token id (rank*max_tok_per_rank + src_tok) there so
    combine/scatter can route each result back to its origin.
  * "xdb" = cross-device barrier: a monotonically bumped i64 flag each rank
    writes into every peer's xdb_mem slot, then spins until its own slot matches
    — an all-ranks handshake that publishes peers' writes before the next stage.
"""
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import arith, const_expr, range_constexpr
from .flydsl_compat import (  # flydsl 0.2.x / 0.3.x differences live here
    T,
    vector,
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from flydsl.expr.rocdl import (
    ballot,
    readlane,
    ds_bpermute,
    fmed3,
    cvt_pk_f32_fp8,
    cvt_pk_fp8_f32,
    cvt_scalef32_pk_f32_fp4,
    cvt_scalef32_pk_fp4_f32,
    cvt_scale_pk8_f32_fp4,
    cvt_scalef32_pk8_fp4_f32,
)
from flydsl.expr.typing import Int32, Int64

import mori.cco.device.flydsl as cco

from . import flydsl_prims as P

from mori.jit.config import detect_wave_size
from mori.jit.core import _target_arch

from .quant_types import fp8_max

WAVE = detect_wave_size()
LANE_MASK = WAVE - 1
LOG2_WAVE = WAVE.bit_length() - 1
_BALLOT_INT = T.i64 if WAVE == 64 else T.i32
_LANE_STRIDE_I32 = WAVE * 4  # one wave of lanes, vec4 (16B) each
# dispatch scatter unroll: gfx12/gfx1250 (WAVE=32) benefits from 4 vec4 streams
# for memory-level parallelism; gfx9 (WAVE=64) stays at 2.
_DISP_NSTREAMS = 4 if WAVE == 32 else 2
_MAIN_STRIDE_I32 = _DISP_NSTREAMS * _LANE_STRIDE_I32

# ── traffic statistics ─────────────────────────────────────────────────────
# The slot offsets below must match the counter block layout of
# include/mori/metrics/traffic_counters.hpp (8-byte slots, n = world size).


def _stats_slot(addr_stats, row, pe):
    return fx.Int64(addr_stats) + (fx.Int64(pe) + fx.Int64(row)) * fx.Int64(8)


def _stats_weight(addr_stats, npes):
    """Sampling weight of the launch in progress; 0 when it is passed over."""
    return fx.Int64(P.load_i64_acquire(_stats_slot(addr_stats, 6 * npes + 4, 6)))


def _stats_active(addr_stats, npes):
    """Whether this launch records its end: it counts, or the next dispatch does."""
    mark = fx.Int64(P.load_i64_acquire(_stats_slot(addr_stats, 6 * npes + 4, 8)))
    return (_stats_weight(addr_stats, npes) + mark) != 0


def _stats_place(row, period):
    """EpStatsSamplePlace of traffic_counters.hpp; must stay the same arithmetic."""
    h = row & fx.Int64(0xFFFFF)
    h = (h * fx.Int64(40503) + fx.Int64(0x9E37)) & fx.Int64(0xFFFFF)
    h = h ^ (h >> fx.Int64(9))
    h = (h * fx.Int64(69621)) & fx.Int64(0xFFFFF)
    h = h ^ (h >> fx.Int64(11))
    return (h * period) >> fx.Int64(20)


# kEpStatsPeriodRefresh of traffic_counters.hpp.
_STATS_PERIOD_REFRESH = 64


def _stats_period_due(addr_stats, npes):
    """Whether this dispatch re-reads the host's period from the mirror (a PCIe read)."""
    state = 6 * npes + 4
    period = fx.Int64(P.load_i64_acquire(_stats_slot(addr_stats, state, 5)))
    seq = fx.Int64(P.load_i64_acquire(_stats_slot(addr_stats, state, 7)))
    every = arith.select(period == 0, fx.Int64(_STATS_PERIOD_REFRESH), period)
    return (seq % every) == 0


def _stats_period_refresh(addr_stats, npes):
    state = 6 * npes + 4
    mirror = fx.Int64(P.load_i64_acquire(_stats_slot(addr_stats, state, 2)))
    period = fx.Int64(P.load_i64_acquire(_stats_slot(mirror, state, 5)))
    P.store_i64_system(_stats_slot(addr_stats, state, 5), arith.constant(0), period)


def _stats_decide(addr_stats, npes):
    """Settles whether this dispatch and its combine count; ONE thread, first, after
    _stats_period_refresh when _stats_period_due."""
    state = 6 * npes + 4
    period = fx.Int64(P.load_i64_acquire(_stats_slot(addr_stats, state, 5)))
    seq = fx.Int64(P.load_i64_acquire(_stats_slot(addr_stats, state, 7)))
    following = seq + fx.Int64(1)
    P.store_i64_system(_stats_slot(addr_stats, state, 7), arith.constant(0), following)
    every = period < 2
    # Never-zero divisor; its result is unused when `every`.
    rows = arith.select(every, fx.Int64(1), period)
    counts = (seq % rows) == _stats_place(seq // rows, rows)
    next_counts = (following % rows) == _stats_place(following // rows, rows)
    weight = arith.select(every, period, arith.select(counts, period, fx.Int64(0)))
    last_passed = arith.select(
        counts, fx.Int64(0), arith.select(next_counts, fx.Int64(1), fx.Int64(0))
    )
    mark = arith.select(every, fx.Int64(0), last_passed)
    P.store_i64_system(_stats_slot(addr_stats, state, 8), arith.constant(0), mark)
    P.store_i64_system(_stats_slot(addr_stats, state, 6), arith.constant(0), weight)


def _stats_dispatch(addr_stats, npes, pe, tokens, *, sent):
    """Counts `tokens` sent to / received from `pe`; last* feeds the next combine."""
    tokens64 = fx.Int64(tokens) * _stats_weight(addr_stats, npes)
    P.atomic_add_global(
        _stats_slot(addr_stats, (0 if sent else 2) * npes, pe), tokens64
    )
    P.store_i64_system(
        _stats_slot(addr_stats, (4 if sent else 5) * npes, pe),
        arith.constant(0),
        tokens64,
    )


def _stats_combine_peer(addr_stats, npes, pe):
    """Moves the counts dispatch left for `pe` into the combine totals, once."""
    back = P.atomic_xchg_global(_stats_slot(addr_stats, 5 * npes, pe), fx.Int64(0))
    home = P.atomic_xchg_global(_stats_slot(addr_stats, 4 * npes, pe), fx.Int64(0))
    P.atomic_add_global(_stats_slot(addr_stats, 1 * npes, pe), back)
    P.atomic_add_global(_stats_slot(addr_stats, 3 * npes, pe), home)


def _stats_call(addr_stats, npes, op):
    P.atomic_add_global(
        _stats_slot(addr_stats, 6 * npes, op), _stats_weight(addr_stats, npes)
    )


def _stats_ticks(addr_stats, npes, op, entered):
    """Adds this launch's duration in device clock ticks; one thread, on its way out."""
    state = 6 * npes + 4
    now = P.realtime()
    prev = fx.Int64(P.load_i64_acquire(_stats_slot(addr_stats, state, 0)))
    limit = fx.Int64(P.load_i64_acquire(_stats_slot(addr_stats, state, 1)))
    seen = prev != 0
    near = arith.select(seen, (entered - prev) < limit, seen)
    start = arith.select(near, prev, entered)
    P.atomic_add_global(
        _stats_slot(addr_stats, 6 * npes, 2 + op),
        (now - start) * _stats_weight(addr_stats, npes),
    )
    P.store_i64_system(_stats_slot(addr_stats, state, 0), arith.constant(0), now)


def _stats_mirror_addr(addr_stats, npes):
    """Host memory the counters are copied to for the host to read; 0 = none."""
    return fx.Int64(P.load_i64_acquire(_stats_slot(addr_stats, 6 * npes + 4, 2)))


def _stats_mirror_slot(addr_stats, addr_mirror, slot):
    P.store_i64_system(
        addr_mirror, slot, P.load_i64_acquire(_stats_slot(addr_stats, 0, slot))
    )


# ── dispatch ──────────────────────────────────────────────────────────────


def make_dispatch(
    *,
    rank,
    npes,
    experts_per_rank,
    experts_per_token,
    hidden_dim,
    hidden_elem_size,
    max_tok_per_rank,
    max_recv,
    block_num,
    warp_num_per_block,
    off_tok_off,
    off_recv_num,
    off_tis,
    off_out_idx,
    off_out_wts,
    off_out_tok,
    off_out_scales=0,
    scale_dim=0,
    scale_type_size=0,
    enable_signal=True,
    replay=False,
    fp4=False,
    enable_stats=False,
):
    # fp4 (e2m1) packs 2 values per byte, so a token is hidden_dim/2 bytes; dispatch
    # is a pure byte mover (no fp4 decode), matching mori v1's plain-fp4 path.
    nbytes = hidden_dim // 2 if fp4 else hidden_dim * hidden_elem_size
    n_i32 = nbytes // 4
    # Dropped-slot marker stored in tok_map (see module docstring "sentinel"):
    # its encoded dest_pe (value // max_recv) equals npes, i.e. no real PE.
    sentinel_val = npes * max_recv
    # Optional per-token scales (e.g. fp4/blockwise quant inputs): forwarded
    # verbatim alongside the token to the dest peer's out_scales (mori parity).
    scale_bytes = scale_dim * scale_type_size
    scale_num_i32 = (scale_bytes + 3) // 4
    enable_scales = scale_bytes > 0

    @flyc.kernel(known_block_size=[warp_num_per_block * WAVE, 1, 1])
    def ep_dispatch(
        arena: Int64,
        addr_inp_tok: Int64,
        addr_inp_idx: Int64,
        addr_inp_wts: Int64,
        addr_tok_map: Int64,
        addr_dest_pe_ctr: Int64,
        addr_disp_bar: Int64,
        addr_total_recv: Int64,
        addr_inp_scales: Int64,
        my_lsa_rank: Int32,
        inp_cur_tok: Int32,
        addr_stats: Int64,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane = tid & LANE_MASK
        warp = tid >> LOG2_WAVE
        global_warp_id = bid * warp_num_per_block + warp
        global_warp_num = block_num * warp_num_per_block
        if const_expr(enable_stats):
            stats_start = P.realtime()
            if global_warp_id == 0:
                if lane == 0:
                    if _stats_period_due(addr_stats, npes):
                        _stats_period_refresh(addr_stats, npes)
                    _stats_decide(addr_stats, npes)
        work_limit = inp_cur_tok * experts_per_token

        window = cco.Window(arena)
        rsrc_inp_idx = create_buffer_resource_from_addr(addr_inp_idx)
        rsrc_inp_wts = create_buffer_resource_from_addr(addr_inp_wts)
        rsrc_tok_map = create_buffer_resource_from_addr(addr_tok_map)
        rsrc_dest_ctr = create_buffer_resource_from_addr(addr_dest_pe_ctr)
        rsrc_disp_bar = create_buffer_resource_from_addr(addr_disp_bar)

        # ── Phase 1: P2P-scatter each (src_tok, k_slot) to its dest PE ──
        for work_idx in range(global_warp_id, work_limit, global_warp_num):
            src_tok = work_idx // experts_per_token
            k_slot = work_idx % experts_per_token
            if const_expr(replay):
                # Replay takes rank and row from the cached tok_map (no atomic), as HIP
                # does: the routing is the handle's, whatever ids this call is given.
                cached = buffer_load(rsrc_tok_map, work_idx, vec_width=1, dtype=T.i32())
                is_dup_or_overflow = arith.cmpi(
                    arith.CmpIPredicate.uge, cached, arith.constant(sentinel_val)
                )
                do_publish = arith.cmpi(
                    arith.CmpIPredicate.ult, cached, arith.constant(sentinel_val)
                )
                dest_pe = arith.select(
                    do_publish, cached // max_recv, arith.constant(0)
                )
                dest_tok_id = cached - dest_pe * max_recv
            else:
                dest_expert = buffer_load(
                    rsrc_inp_idx, work_idx, vec_width=1, dtype=T.i32()
                )
                # Dedup: one token routed to several experts on the SAME dest PE must
                # be sent only once. Each lane l (< k) inspects this token's l-th
                # expert; if a LOWER lane already targets our dest_pe, this
                # (src_tok, k_slot) is a duplicate and gets dropped. safe_lane keeps
                # the probe in-bounds for lanes >= k_slot.
                safe_lane = arith.select(lane < k_slot, lane, 0)
                lane_expert = buffer_load(
                    rsrc_inp_idx,
                    src_tok * experts_per_token + safe_lane,
                    vec_width=1,
                    dtype=T.i32(),
                )
                # An id outside [0, npes * experts_per_rank) marks a slot not to send (-1
                # on padding rows), as in the HIP kernel: drop it like a duplicate, never
                # dedup against it, and clamp its dest_pe to 0. One unsigned compare.
                n_exp = arith.constant(npes * experts_per_rank)
                valid = arith.cmpi(arith.CmpIPredicate.ult, dest_expert, n_exp)
                invalid = arith.cmpi(arith.CmpIPredicate.uge, dest_expert, n_exp)
                dest_pe = arith.select(
                    invalid, arith.constant(0), dest_expert // experts_per_rank
                )
                lane_dest_pe = lane_expert // experts_per_rank
                lane_ok = arith.cmpi(arith.CmpIPredicate.ult, lane_expert, n_exp)
                lane_dups = arith.select(lane_ok, lane_dest_pe == dest_pe, lane_ok)
                dup_per_lane = arith.select(
                    lane_dups, arith.select(lane < k_slot, lane, WAVE), WAVE
                )
                dup_ballot = ballot(_BALLOT_INT(), dup_per_lane < WAVE)
                is_dup = arith.select(invalid, invalid, dup_ballot != 0)
                dest_tok_lane0 = arith.constant(0)
                if lane == 0:
                    if dup_ballot == 0:
                        if valid:
                            peer_tok_off = fx.Int64(
                                window.lsa_ptr(dest_pe, off_tok_off)
                            )
                            dest_tok_lane0 = P.atomic_add_global(
                                peer_tok_off, fx.Int32(1)
                            )
                dest_tok_id = readlane(T.i32(), dest_tok_lane0, 0)
                overflow = dest_tok_id >= max_recv
                is_dup_or_overflow = arith.select(is_dup, is_dup, overflow)
                no_dup = arith.select(is_dup, arith.constant(1), arith.constant(0)) == 0
                in_cap = dest_tok_id < max_recv
                do_publish = arith.select(no_dup, in_cap, no_dup)
                tok_map_entry = arith.select(
                    is_dup_or_overflow, sentinel_val, dest_pe * max_recv + dest_tok_id
                )
                if lane == 0:
                    buffer_store(tok_map_entry, rsrc_tok_map, work_idx)

            if lane == 0:
                if do_publish:
                    # publish this recv slot's origin into the dest peer's tis
                    # (recv slot -> global source token id) for combine routing.
                    src_tok_encoded = rank * max_tok_per_rank + src_tok
                    peer_tis = fx.Int64(window.lsa_ptr(dest_pe, off_tis))
                    buffer_store(
                        src_tok_encoded,
                        create_buffer_resource_from_addr(peer_tis),
                        dest_tok_id,
                    )
                    dest_ctr_addr = fx.Int64(addr_dest_pe_ctr) + fx.Int64(
                        dest_pe
                    ) * fx.Int64(4)
                    P.atomic_add_global(dest_ctr_addr, fx.Int32(1))

            # Per-lane (weight, expert-idx) scatter (lanes < k).
            if lane < experts_per_token:
                if do_publish:
                    weight_src_off = src_tok * experts_per_token + lane
                    weight_val = buffer_load(
                        rsrc_inp_wts, weight_src_off, vec_width=1, dtype=T.f32()
                    )
                    idx_val = buffer_load(
                        rsrc_inp_idx, weight_src_off, vec_width=1, dtype=T.i32()
                    )
                    dest_slot = dest_tok_id * experts_per_token + lane
                    peer_wts = fx.Int64(window.lsa_ptr(dest_pe, off_out_wts))
                    buffer_store(
                        arith.bitcast(T.i32(), weight_val),
                        create_buffer_resource_from_addr(peer_wts),
                        dest_slot,
                    )
                    peer_idx = fx.Int64(window.lsa_ptr(dest_pe, off_out_idx))
                    buffer_store(
                        idx_val, create_buffer_resource_from_addr(peer_idx), dest_slot
                    )

            # Per-token scales scatter: forward the src token's scale_num_i32 dwords
            # to the dest peer's out_scales[dest_tok_id] (lane-strided to cover
            # scale_dim > one wavefront). Verbatim copy (opaque bytes).
            if const_expr(enable_scales):
                if do_publish:
                    rsrc_inp_scales = create_buffer_resource_from_addr(addr_inp_scales)
                    peer_scales = fx.Int64(window.lsa_ptr(dest_pe, off_out_scales))
                    rsrc_peer_scales = create_buffer_resource_from_addr(peer_scales)
                    for k_off in range(lane, scale_num_i32, WAVE):
                        scale_val = buffer_load(
                            rsrc_inp_scales,
                            src_tok * scale_num_i32 + k_off,
                            vec_width=1,
                            dtype=T.i32(),
                        )
                        buffer_store(
                            scale_val,
                            rsrc_peer_scales,
                            dest_tok_id * scale_num_i32 + k_off,
                        )

            # Token-embedding scatter: each lane owns 4 i32 (16B). _DISP_NSTREAMS
            # vec4 streams (chunk + k*_LANE_STRIDE_I32, stride _MAIN_STRIDE_I32) for
            # memory-level parallelism; a one-stream tail covers the remainder.
            # Dropped slots (dup/overflow) set copy_end == lane_i32_off → no-op.
            peer_tok_base = fx.Int64(window.lsa_ptr(dest_pe, off_out_tok))
            remote_tok_addr = peer_tok_base + fx.Int64(dest_tok_id) * fx.Int64(nbytes)
            local_tok_addr = fx.Int64(addr_inp_tok) + fx.Int64(src_tok) * fx.Int64(
                nbytes
            )
            rsrc_src = create_buffer_resource_from_addr(local_tok_addr)
            rsrc_dst = create_buffer_resource_from_addr(remote_tok_addr)
            lane_i32_off = lane * 4
            safe_end_i32 = (n_i32 // _MAIN_STRIDE_I32) * _MAIN_STRIDE_I32
            if const_expr(n_i32 >= _MAIN_STRIDE_I32 and safe_end_i32 > 0):
                copy_end_main = arith.select(
                    is_dup_or_overflow, lane_i32_off, safe_end_i32
                )
                for chunk in range(lane_i32_off, copy_end_main, _MAIN_STRIDE_I32):
                    vecs = [
                        buffer_load(
                            rsrc_src,
                            chunk + k * _LANE_STRIDE_I32,
                            vec_width=4,
                            dtype=T.i32(),
                        )
                        for k in range_constexpr(_DISP_NSTREAMS)
                    ]
                    for k in range_constexpr(_DISP_NSTREAMS):
                        buffer_store(vecs[k], rsrc_dst, chunk + k * _LANE_STRIDE_I32)
            if const_expr(safe_end_i32 < n_i32):
                copy_end_tail = arith.select(is_dup_or_overflow, lane_i32_off, n_i32)
                for chunk in range(
                    lane_i32_off + safe_end_i32, copy_end_tail, _LANE_STRIDE_I32
                ):
                    vec_a = buffer_load(rsrc_src, chunk, vec_width=4, dtype=T.i32())
                    buffer_store(vec_a, rsrc_dst, chunk)
            elif const_expr(n_i32 < _MAIN_STRIDE_I32):
                copy_end_small = arith.select(is_dup_or_overflow, lane_i32_off, n_i32)
                for chunk in range(lane_i32_off, copy_end_small, _LANE_STRIDE_I32):
                    vec_a = buffer_load(rsrc_src, chunk, vec_width=4, dtype=T.i32())
                    buffer_store(vec_a, rsrc_dst, chunk)

        if const_expr(enable_signal):
            # Self-reset total_recv (replaces the host-side total_recv.zero_()):
            # only global warp 0 touches it — lane 0 zeros it here, all lanes
            # accumulate into it in Phase 3. The waitcnt_all + grid barrier below
            # drains this store before the Phase-3 adds; total_recv is local, so
            # no release fence / L2 writeback is needed.
            if global_warp_id == 0:
                if lane == 0:
                    buffer_store(
                        arith.constant(0),
                        create_buffer_resource_from_addr(addr_total_recv),
                        0,
                    )

            # ── Phase 2: grid barrier + per-peer count signal ──
            # s_barrier only syncs wavefronts; drain memory counters first so the
            # token/count stores above are complete before the grid barrier makes
            # them visible to peers (neither gpu.barrier nor HIP __syncthreads waits
            # for vector-memory stores).
            P.waitcnt_all()
            fx.barrier()
            if tid == 0:
                # Write back this XCD's L2; the signal's release covers only block 0's.
                P.fence_system_release()
                P.atomic_add_global(fx.Int64(addr_disp_bar), arith.constant(1))

            local_recv_num = fx.Int64(window.lsa_ptr(my_lsa_rank, off_recv_num))
            if global_warp_id == 0:
                P.spin_until_eq_i32(fx.Int64(addr_disp_bar), block_num)
                buffer_store(arith.constant(0), rsrc_disp_bar, 0)
            for dest_pe in range(lane, npes, WAVE):
                if global_warp_id == 0:
                    signal_value = (
                        buffer_load(rsrc_dest_ctr, dest_pe, vec_width=1, dtype=T.i32())
                        + 1
                    )
                    peer_recv_num = fx.Int64(window.lsa_ptr(dest_pe, off_recv_num))
                    recv_num_remote_addr = peer_recv_num + fx.Int64(rank) * fx.Int64(4)
                    P.spin_until_eq_i32(recv_num_remote_addr, 0)
                    P.store_i32_system(
                        recv_num_remote_addr, arith.constant(0), signal_value
                    )
                    if const_expr(enable_stats):
                        if _stats_weight(addr_stats, npes) != 0:
                            _stats_dispatch(
                                addr_stats, npes, dest_pe, signal_value - 1, sent=True
                            )

            # ── Phase 3: collect per-source counts into total_recv ──
            for src_pe in range(lane, npes, WAVE):
                if global_warp_id == 0:
                    recv_num_src_addr = local_recv_num + fx.Int64(src_pe) * fx.Int64(4)
                    signal_value = P.spin_until_gt_i32(recv_num_src_addr, 0)
                    peer_recv_count = signal_value - 1
                    P.store_i32_system(
                        recv_num_src_addr, arith.constant(0), arith.constant(0)
                    )
                    P.atomic_add_global(fx.Int64(addr_total_recv), peer_recv_count)
                    if const_expr(enable_stats):
                        if _stats_weight(addr_stats, npes) != 0:
                            _stats_dispatch(
                                addr_stats, npes, src_pe, peer_recv_count, sent=False
                            )
                    buffer_store(arith.constant(0), rsrc_dest_ctr, src_pe)

            if const_expr(enable_stats):
                if global_warp_id == 0:
                    if lane == 0:
                        if _stats_weight(addr_stats, npes) != 0:
                            _stats_call(addr_stats, npes, 0)

            if global_warp_id == 0:
                if lane == 0:
                    local_tok_off = fx.Int64(window.lsa_ptr(my_lsa_rank, off_tok_off))
                    P.store_i32_system(
                        local_tok_off, arith.constant(0), arith.constant(0)
                    )

        if const_expr(enable_stats):
            if global_warp_id == 0:
                if lane == 0:
                    if _stats_active(addr_stats, npes):
                        _stats_ticks(addr_stats, npes, 0, stats_start)
                if _stats_weight(addr_stats, npes) != 0:
                    stats_mirror = _stats_mirror_addr(addr_stats, npes)
                    for stats_slot in range(lane, 6 * npes + 4, WAVE):
                        _stats_mirror_slot(addr_stats, stats_mirror, stats_slot)

    @flyc.jit
    def run(
        arena: Int64,
        addr_inp_tok: Int64,
        addr_inp_idx: Int64,
        addr_inp_wts: Int64,
        addr_tok_map: Int64,
        addr_dest_pe_ctr: Int64,
        addr_disp_bar: Int64,
        addr_total_recv: Int64,
        addr_inp_scales: Int64,
        my_lsa_rank: Int32,
        inp_cur_tok: Int32,
        addr_stats: Int64,
        stream=fx.Stream(None),
    ):
        ep_dispatch(
            arena,
            addr_inp_tok,
            addr_inp_idx,
            addr_inp_wts,
            addr_tok_map,
            addr_dest_pe_ctr,
            addr_disp_bar,
            addr_total_recv,
            addr_inp_scales,
            my_lsa_rank,
            inp_cur_tok,
            addr_stats,
        ).launch(
            grid=(block_num, 1, 1),
            block=[warp_num_per_block * WAVE, 1, 1],
            stream=stream,
        )

    return run


# ── combine (gather + scatter/quant) ──────────────────────────────────────


def _V2BF16():
    return T.VectorType.get([2], T.bf16())


def _V2F32():
    return T.VectorType.get([2], T.f32())


def _V4F32():
    return T.VectorType.get([4], T.f32())


def _V8F32():
    return T.VectorType.get([8], T.f32())


def _V1I32():
    return T.VectorType.get([1], T.i32())


def _accum_funcs(hidden_elem_size, fp8_to_bf16=False, fp4=False):
    if fp4:  # fp4 e2m1: i32 = 8 packed fp4 -> v8f32
        if WAVE == 32:
            # gfx1250: one pack-8 instr converts all 8 fp4/i32 at once. The
            # gfx950 pk-2 (cvt_scalef32_pk_*_fp4, src/dst_sel) don't exist here
            # ("Cannot select"); dequant only has the E8M0 scale family
            # (cvt_scale_pk8_f32_fp4), quant has scalef32 (cvt_scalef32_pk8_fp4_f32).
            # Plain fp4 (no microscaling) => scale 1.0, scale_sel 0.
            def to_accum(i32_scalar):
                # dequant uses the E8M0 block-scale (i32); 1.0 == 2^(127-127) => 127.
                return cvt_scale_pk8_f32_fp4(
                    res=_V8F32(),
                    src=i32_scalar,
                    scale=arith.constant(127, type=T.i32()),
                    scale_sel=0,
                )

            def from_accum(acc):
                return cvt_scalef32_pk8_fp4_f32(
                    res=T.i32(), src=acc, scale=arith.constant(1.0, type=T.f32())
                )

            def zero_accum():
                return arith.constant_vector(0.0, _V8F32())

            return to_accum, from_accum, zero_accum

        # NOTE: cvt_scalef32_pk_*_fp4 are gfx950-only (MI350). On gfx942
        # (MI300X) codegen fails "instruction not supported on this GPU".
        # Faithful port of the FlyDSL reference fp4 branch; opt-in (fp4=True).
        def to_accum(i32_scalar):
            one = arith.constant(1.0, type=T.f32())
            pairs = [
                cvt_scalef32_pk_f32_fp4(
                    res=_V2F32(), src=i32_scalar, scale=one, src_sel_index=s
                )
                for s in range(4)
            ]
            lo4 = vector.shuffle(pairs[0], pairs[1], [0, 1, 2, 3])
            hi4 = vector.shuffle(pairs[2], pairs[3], [0, 1, 2, 3])
            return vector.shuffle(lo4, hi4, [0, 1, 2, 3, 4, 5, 6, 7])

        def from_accum(acc):
            one = arith.constant(1.0, type=T.f32())
            old = arith.constant(0, type=T.i32())
            for s in range(4):
                fa = vector.extract(acc, static_position=[s * 2])
                fb = vector.extract(acc, static_position=[s * 2 + 1])
                old = cvt_scalef32_pk_fp4_f32(
                    res=T.i32(),
                    old_vdst=old,
                    src0=fa,
                    src1=fb,
                    scale=one,
                    dst_sel_index=s,
                )
            return old

        def zero_accum():
            return arith.constant_vector(0.0, _V8F32())

        return to_accum, from_accum, zero_accum
    return _accum_funcs_int(hidden_elem_size, fp8_to_bf16)


def _accum_funcs_int(hidden_elem_size, fp8_to_bf16=False):
    """Return (to_accum, from_accum, zero_accum) for one i32 'unit' of the
    transport dtype, mirroring the FlyDSL reference's per-dtype branches.

    Each i32 packs: 2 bf16 (v2f32), 1 f32 (scalar), or 4 fp8 (v4f32).
    """
    if hidden_elem_size == 2:  # bf16: i32 = 2 bf16

        def to_accum(i32_scalar):
            return vector.bitcast(
                _V2BF16(), vector.from_elements(_V1I32(), [i32_scalar])
            ).extf(_V2F32())

        def from_accum(acc):
            return vector.extract(
                vector.bitcast(_V1I32(), acc.truncf(_V2BF16())), static_position=[0]
            )

        def zero_accum():
            return to_accum(arith.constant(0))

    elif hidden_elem_size == 4:  # f32: i32 = 1 f32

        def to_accum(i32_scalar):
            return fx.Float32(arith.bitcast(T.f32(), arith.unwrap(i32_scalar)))

        def from_accum(acc):
            return fx.Int32(arith.bitcast(T.i32(), arith.unwrap(acc)))

        def zero_accum():
            return fx.Float32(arith.constant(0.0, type=T.f32()))

    elif hidden_elem_size == 1:  # fp8 (OCP e4m3): i32 = 4 fp8

        def to_accum(i32_scalar):
            lo = cvt_pk_f32_fp8(res=_V2F32(), src=i32_scalar, word_sel=False)
            hi = cvt_pk_f32_fp8(res=_V2F32(), src=i32_scalar, word_sel=True)
            return vector.shuffle(lo, hi, [0, 1, 2, 3])

        def from_accum(acc):
            f0 = vector.extract(acc, static_position=[0])
            f1 = vector.extract(acc, static_position=[1])
            f2 = vector.extract(acc, static_position=[2])
            f3 = vector.extract(acc, static_position=[3])
            if fp8_to_bf16:  # wire fp8 -> external bf16: v4f32 -> v4bf16 -> 2 i32
                v4bf16 = acc.truncf(T.VectorType.get([4], T.bf16()))
                return vector.bitcast(T.VectorType.get([2], T.i32()), v4bf16)
            zero = arith.constant(0, type=T.i32())
            lo = cvt_pk_fp8_f32(
                res=T.i32(), src_a=f0, src_b=f1, old=zero, word_sel=False
            )
            return cvt_pk_fp8_f32(
                res=T.i32(), src_a=f2, src_b=f3, old=lo, word_sel=True
            )

        def zero_accum():
            return arith.constant_vector(0.0, _V4F32())

    else:
        raise ValueError(f"unsupported hidden_elem_size {hidden_elem_size}")
    return to_accum, from_accum, zero_accum


# Fixed size of the per-block xdb flag counter array for the gather combine entry
# barrier: one i64 per block. combine block_num must not exceed it: the untuned
# fallback clamps to tuning_configs._MAX_COMBINE_BLOCKS, which must equal this.
# Deliberately a hard-coded compile-time constant.
xdb_flag_slots = 256


def make_combine(
    *,
    rank,
    npes,
    experts_per_token,
    hidden_dim,
    hidden_elem_size,
    max_tok_per_rank,
    max_recv,
    block_num,
    warp_num_per_block,
    off_out_tok,
    off_xdb_mem,
    off_out_wts=0,
    enable_weights=True,
    fp4=False,
    _s3_cache=2,
    _unroll=4,
    enable_stats=False,
):
    assert block_num <= xdb_flag_slots, (
        f"combine block_num {block_num} exceeds xdb_flag_slots {xdb_flag_slots}: "
        f"the per-block xdb flag array would overflow"
    )
    # Transport dtype = external dtype. fp4: i32 = 8 fp4.
    _to_accum2, _from_accum2, _zero_accum = _accum_funcs(hidden_elem_size, fp4=fp4)
    nbytes = hidden_dim // 2 if fp4 else hidden_dim * hidden_elem_size
    n_i32 = hidden_dim // 8 if fp4 else nbytes // 4
    # vec4 gather: 4 i32 per load (global_load_dwordx4).
    _use_vec4 = n_i32 % 4 == 0

    @flyc.kernel(known_block_size=[warp_num_per_block * WAVE, 1, 1])
    def ep_combine(
        arena: Int64,
        addr_tok_map: Int64,
        addr_comb_bar: Int64,
        addr_xdb_flag: Int64,
        addr_total_recv: Int64,
        addr_out: Int64,
        addr_out_wts: Int64,
        my_lsa_rank: Int32,
        cur_rank_num_token: Int32,
        addr_stats: Int64,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane = tid & LANE_MASK
        warp = tid >> LOG2_WAVE
        global_warp_id = bid * warp_num_per_block + warp
        global_warp_num = block_num * warp_num_per_block

        window = cco.Window(arena)
        rsrc_tok_map = create_buffer_resource_from_addr(addr_tok_map)
        rsrc_out = create_buffer_resource_from_addr(addr_out)
        rsrc_xdb_flag = create_buffer_resource_from_addr(addr_xdb_flag)

        if const_expr(enable_stats):
            stats_start = P.realtime()
            # Combine totals come from the per-peer counts dispatch left behind.
            if global_warp_id == 0:
                if _stats_weight(addr_stats, npes) != 0:
                    for stats_pe in range(lane, npes, WAVE):
                        _stats_combine_peer(addr_stats, npes, stats_pe)
                    if lane == 0:
                        _stats_call(addr_stats, npes, 1)

        # ── Stage 1: per-block cross-device entry barrier ──
        # Each block owns a PRIVATE flag counter xdb_flag[bid]; all counters stay
        # in lockstep (== combine call count) because every block bumps its own
        # once per call (single writer -> no atomic, no cross-block race). Block 0
        # pushes this call's flag to every peer's shared xdb slot (npes posted
        # writes); then EVERY block independently polls the SAME local slots for
        # its own flag. No shared comb_bar (no atomic contention / reset /
        # cross-call race) and no block-0 funnel; the monotonic flag needs no
        # reset. Polling is local (peer pushes into our slots), so the extra
        # per-block spins add no remote traffic.
        phase = fx.Int64(buffer_load(rsrc_xdb_flag, bid, vec_width=1, dtype=T.i64()))
        # Wave0 strided push: npes > WAVE would split across sibling waves
        # with no forward-progress guarantee, deadlocking the barrier.
        if global_warp_id == 0:
            for p in range(lane, npes, WAVE):
                xdb_remote = fx.Int64(window.lsa_ptr(p, off_xdb_mem)) + fx.Int64(
                    rank
                ) * fx.Int64(8)
                P.store_i64_system(xdb_remote, arith.constant(0), phase)
        # advance this block's private counter for the next call (single writer)
        if tid == 0:
            buffer_store(phase + arith.constant(1, type=T.i64()), rsrc_xdb_flag, bid)
        # block 0 fills the unused tail counters [block_num, xdb_flag_slots) in
        # parallel so a later call that picks a larger block_num still reads
        # synced counters. Nobody reads these slots this call => no cross-block
        # race. block 0 has warp_num_per_block*WAVE threads, which can be < the
        # tail (e.g. WAVE=32, warp=4 => 128 threads < 256-block_num), so stride
        # over the tail in a compile-time-fixed number of rounds (1-2 in practice).
        if const_expr(xdb_flag_slots > block_num):
            if bid == 0:
                _tail = xdb_flag_slots - block_num
                _nthr = warp_num_per_block * WAVE
                for r in range_constexpr((_tail + _nthr - 1) // _nthr):
                    idx = tid + r * _nthr
                    if idx < _tail:
                        buffer_store(
                            phase + arith.constant(1, type=T.i64()),
                            rsrc_xdb_flag,
                            block_num + idx,
                        )
        # every block independently polls the shared local slots (local reads).
        # Use >= (not ==): every block — including late-scheduled ones — reads the
        # slot, so a faster peer can lap us and overwrite its (monotonic) push with
        # a higher call count before our late blocks read it. `>=` still releases
        # (a peer being ahead is the safe direction); `==` would deadlock.
        # Wave0 strided poll: same cross-wave deadlock avoidance as the push.
        if warp == 0:
            for p in range(lane, npes, WAVE):
                xdb_peer_slot = fx.Int64(
                    window.lsa_ptr(my_lsa_rank, off_xdb_mem)
                ) + fx.Int64(p) * fx.Int64(8)
                P.spin_until_ge_i64(xdb_peer_slot, phase)
        fx.barrier()
        # No acquire fence needed here: the gather reads peer out_tok via
        # non-temporal loads (cache-bypassing, always fresh from HBM), and the
        # spin above is a control dependency ordering the gather after the flag.
        # Peer's out_tok is written before its flag push (kernel boundary), so
        # observing the flag implies the data is ready.

        rsrc_out_wts = create_buffer_resource_from_addr(addr_out_wts)

        # ── Stage 2: warp-partitioned remote gather + f32 accumulate ──
        # Register-light i32 (2 bf16, v2f32) reads + `_unroll`-way unroll: each
        # lane keeps `_unroll` independent loads/accumulators in flight per k so
        # a warp hides xGMI read latency with fewer warps (mori WarpAccum,
        # VecBytes=4, Unroll=2). Partition each token's hidden across
        # warps_per_tok warps so small batches still fill the grid.
        STEP = _unroll * WAVE
        safe_tok = arith.select(
            cur_rank_num_token == arith.constant(0),
            arith.constant(1),
            cur_rank_num_token,
        )
        warps_per_tok = (
            arith.constant(global_warp_num) + safe_tok - arith.constant(1)
        ) // safe_tok
        units_per_warp = (
            arith.constant(n_i32) + warps_per_tok - arith.constant(1)
        ) // warps_per_tok
        stage3_total = cur_rank_num_token * warps_per_tok
        for stage3_idx in range(global_warp_id, stage3_total, global_warp_num):
            tok_id = stage3_idx // warps_per_tok
            part_id = stage3_idx % warps_per_tok
            unit_base = part_id * units_per_warp
            tok_map_base = tok_id * experts_per_token
            expert_bases = []
            expert_valids = []
            expert_pes = []
            expert_toks = []
            # Idle lanes (>= experts_per_token) are never read back by
            # readlane, but their tok_map_base+lane can overrun the
            # allocation on the last tokens of a batch. Fold onto slot 0.
            tok_map_lane = arith.select(
                lane < experts_per_token, lane, arith.constant(0)
            )
            encoded_my = buffer_load(
                rsrc_tok_map, tok_map_base + tok_map_lane, vec_width=1, dtype=T.i32()
            )
            for k_slot in range_constexpr(experts_per_token):
                encoded_k = readlane(T.i32(), encoded_my, k_slot)
                dest_pe_k = encoded_k // max_recv
                dest_tok_k = encoded_k % max_recv
                valid_k = dest_pe_k < npes
                safe_pe = arith.select(valid_k, dest_pe_k, arith.constant(rank))
                safe_tok_k = arith.select(valid_k, dest_tok_k, arith.constant(0))
                slot_addr = fx.Int64(window.lsa_ptr(safe_pe, off_out_tok)) + fx.Int64(
                    safe_tok_k
                ) * fx.Int64(nbytes)
                expert_bases.append(slot_addr)
                expert_valids.append(valid_k)
                expert_pes.append(safe_pe)
                expert_toks.append(safe_tok_k)

            # Weights (mori UseWeights): once per token (part 0), reduce the K
            # forwarded weight vectors -> out_weights[tok][e]. Reuses the decode
            # above and overlaps with this warp's hidden gather.
            if const_expr(enable_weights):
                if part_id == arith.constant(0):
                    if lane < experts_per_token:
                        weight_acc = arith.constant(0.0, type=T.f32())
                        for k_slot in range_constexpr(experts_per_token):
                            weight_addr = fx.Int64(
                                window.lsa_ptr(expert_pes[k_slot], off_out_wts)
                            ) + (
                                fx.Int64(expert_toks[k_slot])
                                * fx.Int64(experts_per_token)
                                + fx.Int64(lane)
                            ) * fx.Int64(
                                4
                            )
                            weight_val = buffer_load(
                                create_buffer_resource_from_addr(weight_addr),
                                0,
                                vec_width=1,
                                dtype=T.f32(),
                            )
                            weight_acc = weight_acc + arith.select(
                                expert_valids[k_slot],
                                weight_val,
                                arith.constant(0.0, type=T.f32()),
                            )
                        buffer_store(weight_acc, rsrc_out_wts, tok_map_base + lane)
            rem = arith.constant(n_i32) - unit_base
            eff = arith.select(
                rem < units_per_warp, rem, units_per_warp
            )  # i32 units this warp
            out_base = tok_id * n_i32

            # Nested fn: closure over expert_bases/valids (lists can't be loop-carried).
            def _one(off):  # reduce k contributions for one i32 unit
                vals = []
                for k_slot in range_constexpr(experts_per_token):
                    v = P.load_i32_nt(expert_bases[k_slot], off)
                    vals.append(
                        arith.select(expert_valids[k_slot], v, arith.constant(0))
                    )
                acc = _zero_accum()
                for k_slot in range_constexpr(experts_per_token):
                    acc = acc + _to_accum2(vals[k_slot])
                buffer_store(_from_accum2(acc), rsrc_out, out_base + off)

            if const_expr(_use_vec4):
                # Vec4 path: load 4 i32 (16B, global_load_dwordx4) per expert
                # per iteration, reducing xGMI load count 4×.
                VEC = 4
                STEP_CHUNK = WAVE * VEC
                STEP_V4 = _unroll * STEP_CHUNK

                def _load_expert_vecs(off):
                    vecs = []
                    valids = []
                    for k_slot in range_constexpr(experts_per_token):
                        vecs.append(P.load_v4i32_nt(expert_bases[k_slot], off))
                        valids.append(expert_valids[k_slot])
                    return vecs, valids

                def _accum_loop():
                    main_end = (eff // STEP_V4) * STEP_V4
                    for u in range(lane * VEC, main_end, STEP_V4):
                        base = unit_base + u
                        # Issue all remote loads first (both unroll rounds) so stores
                        # in the j/r nest cannot block the next load batch.
                        pre_vecs = []
                        pre_valids = []
                        for r in range_constexpr(_unroll):
                            off_r = base + r * STEP_CHUNK
                            vecs_r, valids_r = _load_expert_vecs(off_r)
                            pre_vecs.append(vecs_r)
                            pre_valids.append(valids_r)
                        # Reduce+store: j outer, r inner (unroll innermost).
                        for j in range_constexpr(VEC):
                            for r in range_constexpr(_unroll):
                                off = base + r * STEP_CHUNK
                                acc = _zero_accum()
                                for k_slot in range_constexpr(experts_per_token):
                                    elem = vector.extract(
                                        pre_vecs[r][k_slot], static_position=[j]
                                    )
                                    v = arith.select(
                                        pre_valids[r][k_slot], elem, arith.constant(0)
                                    )
                                    acc = acc + _to_accum2(v)
                                buffer_store(
                                    _from_accum2(acc), rsrc_out, out_base + off + j
                                )
                    for u in range(main_end + lane, eff, WAVE):
                        _one(unit_base + u)

            else:

                def _accum_loop():
                    main_end = (eff // STEP) * STEP
                    for u in range(lane, main_end, STEP):
                        base = unit_base + u
                        pre_vals = []
                        for r in range_constexpr(_unroll):
                            off_r = base + r * WAVE
                            vals_r = []
                            for k_slot in range_constexpr(experts_per_token):
                                v = P.load_i32_nt(expert_bases[k_slot], off_r)
                                vals_r.append(
                                    arith.select(
                                        expert_valids[k_slot], v, arith.constant(0)
                                    )
                                )
                            pre_vals.append(vals_r)
                        for r in range_constexpr(_unroll):
                            off = base + r * WAVE
                            acc = _zero_accum()
                            for k_slot in range_constexpr(experts_per_token):
                                acc = acc + _to_accum2(pre_vals[r][k_slot])
                            buffer_store(_from_accum2(acc), rsrc_out, out_base + off)
                    for u in range(main_end + lane, eff, WAVE):
                        _one(unit_base + u)

            _accum_loop()

        # No exit barrier: the per-block monotonic flag needs no reset, and gather
        # does no post-completion work, so kernel retirement (stream-ordered) is
        # the only completion signal the host needs. This removes the former
        # (block_num-1)-way contended atomic_add on comb_bar.

        if const_expr(enable_stats):
            # Timing: every block reports in on comb_bar (unused in this kernel) and
            # thread 0 of block 0 waits for all, so it times the whole launch.
            if _stats_active(addr_stats, npes):
                P.waitcnt_all()
                fx.barrier()
                if tid == 0:
                    P.atomic_add_global(fx.Int64(addr_comb_bar), arith.constant(1))
                if global_warp_id == 0:
                    if lane == 0:
                        P.spin_until_eq_i32(fx.Int64(addr_comb_bar), block_num)
                        P.store_i32_system(
                            fx.Int64(addr_comb_bar),
                            arith.constant(0),
                            arith.constant(0),
                        )
                        _stats_ticks(addr_stats, npes, 1, stats_start)
                    if _stats_weight(addr_stats, npes) != 0:
                        stats_mirror = _stats_mirror_addr(addr_stats, npes)
                        for stats_slot in range(lane, 6 * npes + 4, WAVE):
                            _stats_mirror_slot(addr_stats, stats_mirror, stats_slot)

    @flyc.jit
    def run(
        arena: Int64,
        addr_tok_map: Int64,
        addr_comb_bar: Int64,
        addr_xdb_flag: Int64,
        addr_total_recv: Int64,
        addr_out: Int64,
        addr_out_wts: Int64,
        my_lsa_rank: Int32,
        cur_rank_num_token: Int32,
        addr_stats: Int64,
        stream=fx.Stream(None),
    ):
        ep_combine(
            arena,
            addr_tok_map,
            addr_comb_bar,
            addr_xdb_flag,
            addr_total_recv,
            addr_out,
            addr_out_wts,
            my_lsa_rank,
            cur_rank_num_token,
            addr_stats,
        ).launch(
            grid=(block_num, 1, 1),
            block=[warp_num_per_block * WAVE, 1, 1],
            stream=stream,
        )

    return run


# cvt_pk_fp8_f32 is e4m3fnuz on gfx942 (max 240; above it yields NaN), OCP on gfx950.
_FP8_MAX = fp8_max(_target_arch())
# Smallest amax whose 1x128 scale amax/_FP8_MAX is a normal f32 (so 1/scale is finite).
_FP8_MIN_AMAX = _FP8_MAX * 2.0**-126


def _fabs(f):
    return arith.maximumf(f, arith.negf(f))


def _bf16x2(i32_scalar):  # i32 (2 bf16) -> v2f32
    return vector.bitcast(_V2BF16(), vector.from_elements(_V1I32(), [i32_scalar])).extf(
        _V2F32()
    )


def _warp_amax(lane, v, lanes=WAVE):
    """Max-reduce an f32 across each aligned run of `lanes` lanes (butterfly via
    ds_bpermute, per-lane gather index). Every lane returns its run's max; raw
    values in/out."""
    for off in tuple(lanes >> i for i in range(1, lanes.bit_length())):
        idx = arith.unwrap((lane ^ off) * 4)  # byte addr = lane*4
        o = ds_bpermute(T.i32(), idx, arith.bitcast(T.i32(), arith.unwrap(v)))
        v = arith.maximumf(v, arith.bitcast(T.f32(), o))
    return v


def _block_scale(amax):
    """1x128 f32 scale and its inverse: amax / _FP8_MAX, so the block spans the
    whole fp8 range; 1 when that scale would be subnormal (e.g. an all-zero block)."""
    fp8max = arith.constant(_FP8_MAX, type=T.f32())
    one = arith.constant(1.0, type=T.f32())
    scaled = amax >= arith.constant(_FP8_MIN_AMAX, type=T.f32())
    scale = arith.select(scaled, arith.divf(amax, fp8max), one)
    inv = arith.select(scaled, arith.divf(fp8max, amax), one)
    return scale, inv


def _e8m0_scale(amax):
    """1x32 E8M0 scale (biased exponent e, i32) and its inverse 2^(127-e) (f32):
    quant_types.e8m0_round_up, the smallest 2^k with amax / 2^k <= _FP8_MAX."""
    t = arith.mulf(amax, arith.constant(1.0 / _FP8_MAX, type=T.f32()))
    bits = arith.bitcast(T.i32(), arith.unwrap(t))
    e = (arith.constant(0x7FFFFFFF) & bits) + arith.constant(0x7FFFFF)
    e = e >> arith.constant(23)
    e = arith.select(e < arith.constant(1), arith.constant(1), e)
    e = arith.select(e > arith.constant(254), arith.constant(254), e)
    inv_bits = (arith.constant(254) - e) << arith.constant(23)
    return e, arith.bitcast(T.f32(), arith.unwrap(inv_bits))


def make_combine_scatter(
    *,
    rank,
    npes,
    experts_per_token,
    hidden_dim,
    hidden_elem_size,
    max_tok_per_rank,
    max_recv,
    block_num,
    warp_num_per_block,
    off_out_tok,
    off_comb_inp,
    off_tis,
    off_xdb_mem,
    off_out_wts=0,
    off_comb_wts=0,
    off_comb_scales=0,
    enable_weights=True,
    fp8_blockwise=False,
    quant_group=128,
    _s3_cache=2,
    enable_stats=False,
):
    """Scatter combine (mori useExternalInpBuffer / _nop2p path).

    Stage 1  each computing rank P2P-WRITES its post-expert tokens back to the
             ORIGIN rank's comb_inp[computing_rank*M + origin_lid] (origin from
             tis); under fp8_blockwise the bf16 token is quantized to fp8 on write.
    Stage 2  cross-device barrier.
    Stage 3  origin rank LOCAL-reads comb_inp[dest_pe*M + tok] for its token's k
             expert PEs (from tok_map) and reduces (fp8->bf16 dequant if quantized).

    fp8_blockwise scales each quant_group elements: 128 with an f32 amax/fp8_max
    scale (fp8_blockwise_1x128), 32 with an E8M0 one (fp8_blockwise_1x32).

    vs the gather path: 2 passes (remote write + local read) but compresses the
    transport to fp8; the natural home for fp8_blockwise (gather has no
    Stage-1 writer to compress at)."""
    if fp8_blockwise and WAVE != 64:
        raise NotImplementedError(
            "fp8_blockwise combine's coalesced path assumes wave64 (one wave == one "
            "128-element chunk); wave32 (gfx12) port is TODO"
        )
    # blockwise uses the fp8->bf16 accum (output bf16, wire fp8) + per-block scale.
    wire_elem_size = 1 if fp8_blockwise else hidden_elem_size
    to_acc, from_acc, zero_acc = _accum_funcs(wire_elem_size, fp8_blockwise)
    inp_nbytes = hidden_dim * hidden_elem_size  # source out_tok (bf16/f32)
    wire_nbytes = hidden_dim * wire_elem_size  # comb_inp transport
    wire_n_i32 = wire_nbytes // 4
    out_n_i32 = (hidden_dim * 2) // 4 if fp8_blockwise else wire_n_i32
    out_step_mult = 2 if fp8_blockwise else 1
    if fp8_blockwise:
        if quant_group not in (32, 128):
            raise ValueError(f"quant_group must be 32 or 128, got {quant_group}")
        # one wave-wide i32 load (2 bf16 a lane) covers a 128-element chunk
        chunk_elems = 2 * WAVE
        assert (
            hidden_dim % chunk_elems == 0
        ), f"fp8_blockwise combine needs hidden_dim % {chunk_elems} == 0"
        n_chunks = hidden_dim // chunk_elems
        chunk_i32_fp8 = chunk_elems // 4  # fp8 i32 units per chunk (=32)
        group_lanes = quant_group // 2
        e8m0 = quant_group == 32
        # Per-token scale row: an f32 per 1x128 block or an E8M0 byte per 1x32
        # group, so a chunk's scales are one dword either way.
        scale_row_bytes = n_chunks * 4

    @flyc.kernel(known_block_size=[warp_num_per_block * WAVE, 1, 1])
    def ep_combine_s(
        arena: Int64,
        addr_tok_map: Int64,
        addr_comb_bar: Int64,
        addr_xdb_flag: Int64,
        addr_total_recv: Int64,
        addr_out: Int64,
        addr_out_wts: Int64,
        my_lsa_rank: Int32,
        cur_rank_num_token: Int32,
        addr_stats: Int64,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane = tid & LANE_MASK
        warp = tid >> LOG2_WAVE
        global_warp_id = bid * warp_num_per_block + warp
        global_warp_num = block_num * warp_num_per_block
        grid_thread_id = bid * (warp_num_per_block * WAVE) + tid

        window = cco.Window(arena)
        rsrc_tok_map = create_buffer_resource_from_addr(addr_tok_map)
        rsrc_comb_bar = create_buffer_resource_from_addr(addr_comb_bar)
        rsrc_total_recv = create_buffer_resource_from_addr(addr_total_recv)

        if const_expr(enable_stats):
            stats_start = P.realtime()
            if global_warp_id == 0:
                if _stats_weight(addr_stats, npes) != 0:
                    for stats_pe in range(lane, npes, WAVE):
                        _stats_combine_peer(addr_stats, npes, stats_pe)
                    if lane == 0:
                        _stats_call(addr_stats, npes, 1)
        rsrc_tis = create_buffer_resource_from_addr(
            fx.Int64(window.lsa_ptr(my_lsa_rank, off_tis))
        )
        rsrc_out = create_buffer_resource_from_addr(addr_out)
        rsrc_out_wts = create_buffer_resource_from_addr(addr_out_wts)
        xdb_cur_flag = P.load_i64_acquire(fx.Int64(addr_xdb_flag))
        total_recv = buffer_load(rsrc_total_recv, 0, vec_width=1, dtype=T.i32())

        # ── Stage 1: scatter post-expert tokens back to origin's comb_inp ──
        src_tok_base = fx.Int64(window.lsa_ptr(my_lsa_rank, off_out_tok))
        for recv_slot in range(global_warp_id, total_recv, global_warp_num):
            # tis encodes origin = src_pe*max_tok_per_rank + local_id
            encoded_origin = buffer_load(
                rsrc_tis, recv_slot, vec_width=1, dtype=T.i32()
            )
            origin_pe = encoded_origin // max_tok_per_rank
            origin_lid = encoded_origin % max_tok_per_rank
            dst = fx.Int64(window.lsa_ptr(origin_pe, off_comb_inp)) + (
                fx.Int64(rank * max_tok_per_rank + origin_lid)
            ) * fx.Int64(wire_nbytes)
            src = src_tok_base + fx.Int64(recv_slot) * fx.Int64(inp_nbytes)
            rsrc_src = create_buffer_resource_from_addr(src)
            rsrc_dst = create_buffer_resource_from_addr(dst)
            if const_expr(fp8_blockwise):
                # Blockwise fp8 quant, COALESCED + sub-wave reduce. Per 128-element
                # chunk: lanes load it coalesced (lane l -> elems 2l,2l+1), a
                # ds_bpermute butterfly over each group's lanes gives them the
                # group amax, then lane pairs combine their 2 fp8 each into one
                # i32 (even lane writes, coalesced). quant = clamp(v / scale).
                scale_dst = fx.Int64(
                    window.lsa_ptr(origin_pe, off_comb_scales)
                ) + fx.Int64(rank * max_tok_per_rank + origin_lid) * fx.Int64(
                    scale_row_bytes
                )
                rsrc_scales = create_buffer_resource_from_addr(scale_dst)
                fp8max = arith.constant(_FP8_MAX, type=T.f32())
                nlim = arith.constant(-_FP8_MAX, type=T.f32())
                for chunk in range_constexpr(n_chunks):
                    v2 = _bf16x2(
                        buffer_load(
                            rsrc_src,
                            chunk * WAVE + lane,
                            vec_width=1,
                            dtype=T.i32(),
                        )
                    )
                    e0 = vector.extract(v2, static_position=[0])
                    e1 = vector.extract(v2, static_position=[1])
                    amax = _warp_amax(
                        lane, arith.maximumf(_fabs(e0), _fabs(e1)), group_lanes
                    )
                    if const_expr(e8m0):
                        e, inv = _e8m0_scale(amax)
                        # the chunk's 4 group exponents, byte g = group g
                        packed_e = readlane(T.i32(), e, 0)
                        for g in range_constexpr(1, 4):
                            e_g = readlane(T.i32(), e, g * group_lanes)
                            packed_e = packed_e | (e_g << arith.constant(8 * g))
                        if lane == 0:
                            buffer_store(packed_e, rsrc_scales, chunk)
                    else:
                        scale, inv = _block_scale(amax)
                        if lane == 0:
                            buffer_store(scale, rsrc_scales, chunk)
                    f0 = fmed3(T.f32(), arith.mulf(e0, inv), fp8max, nlim)
                    f1 = fmed3(T.f32(), arith.mulf(e1, inv), fp8max, nlim)
                    my_packed = cvt_pk_fp8_f32(
                        res=T.i32(),
                        src_a=f0,
                        src_b=f1,
                        old=arith.constant(0, type=T.i32()),
                        word_sel=False,
                    )
                    # neighbour (lane^1)'s 2 fp8 (its low 16) via ds_bpermute.
                    nbr_packed = ds_bpermute(
                        T.i32(),
                        arith.unwrap((lane ^ arith.constant(1)) * arith.constant(4)),
                        arith.unwrap(my_packed),
                    )
                    my_lo16 = my_packed & arith.constant(0xFFFF)
                    packed_pair = my_lo16 | (
                        (nbr_packed & arith.constant(0xFFFF)) << arith.constant(16)
                    )
                    if (lane & arith.constant(1)) == arith.constant(0):
                        buffer_store(
                            packed_pair,
                            rsrc_dst,
                            chunk * chunk_i32_fp8 + (lane >> arith.constant(1)),
                        )
            else:
                for elem in range(lane, wire_n_i32, WAVE):
                    v = buffer_load(rsrc_src, elem, vec_width=1, dtype=T.i32())
                    buffer_store(v, rsrc_dst, elem)
            if const_expr(enable_weights):
                # forward this recv slot's weights (dispatch put them in out_wts[recv_slot])
                # to the ORIGIN's comb_wts[computing_rank*M + lid] (dedicated
                # region; reusing out_wts would collide with dispatch's layout).
                weight_src = fx.Int64(
                    window.lsa_ptr(my_lsa_rank, off_out_wts)
                ) + fx.Int64(recv_slot) * fx.Int64(experts_per_token) * fx.Int64(4)
                weight_dst = fx.Int64(
                    window.lsa_ptr(origin_pe, off_comb_wts)
                ) + fx.Int64(rank * max_tok_per_rank + origin_lid) * fx.Int64(
                    experts_per_token
                ) * fx.Int64(
                    4
                )
                if lane < experts_per_token:
                    weight_val = buffer_load(
                        create_buffer_resource_from_addr(weight_src),
                        lane,
                        vec_width=1,
                        dtype=T.i32(),
                    )
                    buffer_store(
                        weight_val, create_buffer_resource_from_addr(weight_dst), lane
                    )

        # ── Stage 2: cross-device barrier ──
        # Grid sync ensures all blocks finished Stage-1 scatter writes.
        # Block 0 then handles xdb and signals completion via comb_bar.
        P.fence_system_release()
        fx.barrier()
        if tid == 0:
            P.atomic_add_global(fx.Int64(addr_comb_bar), arith.constant(1))
        if grid_thread_id < npes:
            P.spin_until_eq_i32(fx.Int64(addr_comb_bar), block_num)
            P.fence_system_acquire()
            xdb_remote = fx.Int64(
                window.lsa_ptr(grid_thread_id, off_xdb_mem)
            ) + fx.Int64(rank) * fx.Int64(8)
            P.store_i64_system(xdb_remote, arith.constant(0), xdb_cur_flag)
        if grid_thread_id == 0:
            P.atomic_add_global(
                fx.Int64(addr_xdb_flag), arith.constant(1, type=T.i64())
            )
        if grid_thread_id < npes:
            xdb_slot = fx.Int64(window.lsa_ptr(my_lsa_rank, off_xdb_mem)) + fx.Int64(
                grid_thread_id
            ) * fx.Int64(8)
            P.spin_until_eq_i64(xdb_slot, xdb_cur_flag)
        if bid == 0:
            fx.barrier()
            if tid == 0:
                P.store_i32_system(
                    fx.Int64(addr_comb_bar),
                    arith.constant(0),
                    arith.constant(block_num + 1),
                )
        if bid != 0:
            if tid == 0:
                P.spin_until_gt_i32(fx.Int64(addr_comb_bar), block_num)
            fx.barrier()
            if tid == 0:
                P.atomic_add_global(fx.Int64(addr_comb_bar), arith.constant(1))

        # ── Stage 3: local read of comb_inp + reduce ──
        comb_inp_base = fx.Int64(window.lsa_ptr(my_lsa_rank, off_comb_inp))
        safe_tok = arith.select(
            cur_rank_num_token == arith.constant(0),
            arith.constant(1),
            cur_rank_num_token,
        )
        warps_per_tok = (
            arith.constant(global_warp_num) + safe_tok - arith.constant(1)
        ) // safe_tok
        units_per_warp = (
            arith.constant(wire_n_i32) + warps_per_tok - arith.constant(1)
        ) // warps_per_tok
        stage3_total = cur_rank_num_token * warps_per_tok
        for stage3_idx in range(global_warp_id, stage3_total, global_warp_num):
            tok_id = stage3_idx // warps_per_tok
            part_id = stage3_idx % warps_per_tok
            unit_base = part_id * units_per_warp
            tok_map_base = tok_id * experts_per_token
            expert_rsrcs = []
            expert_valids = []
            expert_pes = []
            expert_scales = []
            for k_slot in range_constexpr(experts_per_token):
                encoded_k = buffer_load(
                    rsrc_tok_map, tok_map_base + k_slot, vec_width=1, dtype=T.i32()
                )
                dest_pe = encoded_k // max_recv
                valid = dest_pe < npes
                safe_pe = arith.select(valid, dest_pe, arith.constant(rank))
                # LOCAL comb_inp[computing_pe*M + tok_id]
                src_addr = comb_inp_base + (
                    fx.Int64(safe_pe) * fx.Int64(max_tok_per_rank) + fx.Int64(tok_id)
                ) * fx.Int64(wire_nbytes)
                expert_rsrcs.append(create_buffer_resource_from_addr(src_addr))
                expert_valids.append(valid)
                expert_pes.append(safe_pe)
                if const_expr(fp8_blockwise):
                    scale_addr = fx.Int64(
                        window.lsa_ptr(my_lsa_rank, off_comb_scales)
                    ) + (
                        fx.Int64(safe_pe) * fx.Int64(max_tok_per_rank)
                        + fx.Int64(tok_id)
                    ) * fx.Int64(
                        scale_row_bytes
                    )
                    expert_scales.append(create_buffer_resource_from_addr(scale_addr))
            if const_expr(enable_weights):
                if part_id == arith.constant(0):
                    if lane < experts_per_token:
                        weight_acc = arith.constant(0.0, type=T.f32())
                        for k_slot in range_constexpr(experts_per_token):
                            # LOCAL comb_wts[computing_pe*M + tok_id] (scattered in S1)
                            weight_addr = (
                                fx.Int64(window.lsa_ptr(my_lsa_rank, off_comb_wts))
                                + (
                                    fx.Int64(expert_pes[k_slot])
                                    * fx.Int64(max_tok_per_rank)
                                    + fx.Int64(tok_id)
                                )
                                * fx.Int64(experts_per_token)
                                * fx.Int64(4)
                                + fx.Int64(lane) * fx.Int64(4)
                            )
                            weight_val = buffer_load(
                                create_buffer_resource_from_addr(weight_addr),
                                0,
                                vec_width=1,
                                dtype=T.f32(),
                            )
                            weight_acc = weight_acc + arith.select(
                                expert_valids[k_slot],
                                weight_val,
                                arith.constant(0.0, type=T.f32()),
                            )
                        buffer_store(weight_acc, rsrc_out_wts, tok_map_base + lane)
            rem = arith.constant(wire_n_i32) - unit_base
            eff = arith.select(rem < units_per_warp, rem, units_per_warp)
            out_base = tok_id * out_n_i32

            def _one(off):
                acc = zero_acc()
                # blockwise: the 4 fp8 of an i32 unit sit in one group -> one scale
                # per unit, in the scale dword of the unit's 128-element chunk.
                if const_expr(fp8_blockwise):
                    scale_dword = off // arith.constant(chunk_i32_fp8)
                    if const_expr(e8m0):
                        # byte (off/8)%4 of the dword: the unit's 32-element group
                        group_in_chunk = (off >> arith.constant(3)) & arith.constant(3)
                        e_shift = group_in_chunk << arith.constant(3)
                for k_slot in range_constexpr(experts_per_token):
                    v = buffer_load(
                        expert_rsrcs[k_slot],
                        off,
                        vec_width=1,
                        dtype=T.i32(),
                        cache_modifier=_s3_cache,
                    )
                    v = arith.select(expert_valids[k_slot], v, arith.constant(0))
                    if const_expr(fp8_blockwise):
                        if const_expr(e8m0):
                            scale_e = buffer_load(
                                expert_scales[k_slot],
                                scale_dword,
                                vec_width=1,
                                dtype=T.i32(),
                            )
                            scale_e = (scale_e >> e_shift) & arith.constant(0xFF)
                            scale = arith.bitcast(
                                T.f32(), arith.unwrap(scale_e << arith.constant(23))
                            )
                        else:
                            scale = buffer_load(
                                expert_scales[k_slot],
                                scale_dword,
                                vec_width=1,
                                dtype=T.f32(),
                            )
                        # invalid expert -> v already 0; force finite scale so a
                        # stale/garbage comb_scales slot can't make 0*NaN = NaN.
                        scale = arith.select(
                            expert_valids[k_slot],
                            scale,
                            arith.constant(1.0, type=T.f32()),
                        )
                        acc = acc + to_acc(v) * scale
                    else:
                        acc = acc + to_acc(v)
                buffer_store(from_acc(acc), rsrc_out, out_base + off * out_step_mult)

            def _loop():
                for u in range(lane, eff, WAVE):
                    _one(unit_base + u)

            _loop()

        if const_expr(enable_stats):
            # Timing: every block reports in, taking comb_bar from the 2 * block_num
            # of stage 2 to 3 * block_num, which thread 0 of block 0 waits for below.
            if _stats_active(addr_stats, npes):
                P.waitcnt_all()
                fx.barrier()
                if tid == 0:
                    P.atomic_add_global(fx.Int64(addr_comb_bar), arith.constant(1))

        if global_warp_id == 0:
            if lane == 0:
                if const_expr(enable_stats):
                    P.spin_until_gt_i32(
                        fx.Int64(addr_comb_bar),
                        arith.select(
                            _stats_active(addr_stats, npes),
                            fx.Int32(3 * block_num - 1),
                            fx.Int32(2 * block_num - 1),
                        ),
                    )
                else:
                    P.spin_until_gt_i32(fx.Int64(addr_comb_bar), 2 * block_num - 1)
                buffer_store(arith.constant(0), rsrc_comb_bar, 0)

        if const_expr(enable_stats):
            if global_warp_id == 0:
                if lane == 0:
                    if _stats_active(addr_stats, npes):
                        _stats_ticks(addr_stats, npes, 1, stats_start)
                if _stats_weight(addr_stats, npes) != 0:
                    stats_mirror = _stats_mirror_addr(addr_stats, npes)
                    for stats_slot in range(lane, 6 * npes + 4, WAVE):
                        _stats_mirror_slot(addr_stats, stats_mirror, stats_slot)

    @flyc.jit
    def run(
        arena: Int64,
        addr_tok_map: Int64,
        addr_comb_bar: Int64,
        addr_xdb_flag: Int64,
        addr_total_recv: Int64,
        addr_out: Int64,
        addr_out_wts: Int64,
        my_lsa_rank: Int32,
        cur_rank_num_token: Int32,
        addr_stats: Int64,
        stream=fx.Stream(None),
    ):
        ep_combine_s(
            arena,
            addr_tok_map,
            addr_comb_bar,
            addr_xdb_flag,
            addr_total_recv,
            addr_out,
            addr_out_wts,
            my_lsa_rank,
            cur_rank_num_token,
            addr_stats,
        ).launch(
            grid=(block_num, 1, 1),
            block=[warp_num_per_block * WAVE, 1, 1],
            stream=stream,
        )

    return run


# ── StdMoE convert ────────────────────────────────────────────────────────


def _to_accum2(i32_scalar):  # i32 (2 bf16) -> v2f32
    return vector.bitcast(_V2BF16(), vector.from_elements(_V1I32(), [i32_scalar])).extf(
        _V2F32()
    )


def _from_accum2(v2f32):  # v2f32 -> i32 (2 bf16)
    return vector.extract(
        vector.bitcast(_V1I32(), v2f32.truncf(_V2BF16())), static_position=[0]
    )


def _splat2(f32_scalar):  # f32 -> v2f32 (broadcast)
    return vector.from_elements(_V2F32(), [f32_scalar, f32_scalar])


def make_convert_dispatch_output(
    *,
    rank,
    experts_per_rank,
    experts_per_token,
    hidden_dim,
    hidden_elem_size,
    max_tok_per_expert,
    block_num,
    warp_num_per_block,
):
    """Per-expert packing of dispatched tokens. One warp per (recv_tok, k_slot):
    lane0 bumps packed_cnt[localExpert] to claim a slot, then the warp copies the
    token embedding into packed_x[slot]."""
    assert hidden_elem_size == 2, "stdmoe convert is bf16-only"
    nbytes = hidden_dim * hidden_elem_size
    n_i32 = nbytes // 4

    @flyc.kernel(known_block_size=[warp_num_per_block * WAVE, 1, 1])
    def convert_disp(
        addr_out_tok: Int64,
        addr_out_idx: Int64,
        addr_tis: Int64,
        addr_total_recv: Int64,
        addr_packed_x: Int64,
        addr_packed_cnt: Int64,
        addr_packed_src: Int64,
        addr_slot_map: Int64,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane = tid & LANE_MASK
        warp = tid >> LOG2_WAVE
        global_warp_id = bid * warp_num_per_block + warp
        global_warp_num = block_num * warp_num_per_block

        rsrc_out_idx = create_buffer_resource_from_addr(addr_out_idx)
        rsrc_tis = create_buffer_resource_from_addr(addr_tis)
        rsrc_total_recv = create_buffer_resource_from_addr(addr_total_recv)
        rsrc_packed_src = create_buffer_resource_from_addr(addr_packed_src)

        total_recv = buffer_load(rsrc_total_recv, 0, vec_width=1, dtype=T.i32())
        work_limit = total_recv * experts_per_token
        for i in range(global_warp_id, work_limit, global_warp_num):
            recv_tok = i // experts_per_token
            expert = buffer_load(rsrc_out_idx, i, vec_width=1, dtype=T.i32())
            local_expert = expert - arith.constant(rank * experts_per_rank)
            # MUST be unsigned ult: signed slt would treat negative local_expert
            # (non-local experts) as in-range and trigger an OOB copy.
            is_local = arith.cmpi(
                arith.CmpIPredicate.ult, local_expert, arith.constant(experts_per_rank)
            )
            # lane0 claims a per-expert packing slot, then broadcasts.
            slot_lane0 = arith.constant(0)
            if lane == 0:
                if is_local:
                    cnt_addr = fx.Int64(addr_packed_cnt) + fx.Int64(
                        local_expert
                    ) * fx.Int64(4)
                    slot_lane0 = P.atomic_add_global(cnt_addr, fx.Int32(1))
            slot = readlane(T.i32(), slot_lane0, 0)
            safe_local_expert = arith.select(is_local, local_expert, arith.constant(0))
            packed_lin_idx = (
                safe_local_expert * arith.constant(max_tok_per_expert) + slot
            )
            slot_val = arith.select(
                is_local, fx.Int64(packed_lin_idx), arith.constant(-1, type=T.i64())
            )
            if lane == 0:
                P.store_i64_system(
                    fx.Int64(addr_slot_map) + fx.Int64(i) * fx.Int64(8),
                    arith.constant(0),
                    slot_val,
                )
                if is_local:
                    src = buffer_load(rsrc_tis, recv_tok, vec_width=1, dtype=T.i32())
                    buffer_store(src, rsrc_packed_src, packed_lin_idx)
            if is_local:
                dst = fx.Int64(addr_packed_x) + fx.Int64(packed_lin_idx) * fx.Int64(
                    nbytes
                )
                src_t = fx.Int64(addr_out_tok) + fx.Int64(recv_tok) * fx.Int64(nbytes)
                rsrc_dst = create_buffer_resource_from_addr(dst)
                rsrc_src = create_buffer_resource_from_addr(src_t)
                for chunk in range(lane * 4, n_i32, _LANE_STRIDE_I32):
                    v = buffer_load(rsrc_src, chunk, vec_width=4, dtype=T.i32())
                    buffer_store(v, rsrc_dst, chunk)

    @flyc.jit
    def run(
        addr_out_tok: Int64,
        addr_out_idx: Int64,
        addr_tis: Int64,
        addr_total_recv: Int64,
        addr_packed_x: Int64,
        addr_packed_cnt: Int64,
        addr_packed_src: Int64,
        addr_slot_map: Int64,
        stream=fx.Stream(None),
    ):
        convert_disp(
            addr_out_tok,
            addr_out_idx,
            addr_tis,
            addr_total_recv,
            addr_packed_x,
            addr_packed_cnt,
            addr_packed_src,
            addr_slot_map,
        ).launch(
            grid=(block_num, 1, 1),
            block=[warp_num_per_block * WAVE, 1, 1],
            stream=stream,
        )

    return run


def make_convert_combine_input(
    *,
    rank,
    experts_per_rank,
    experts_per_token,
    hidden_dim,
    hidden_elem_size,
    max_tok_per_expert,
    block_num,
    warp_num_per_block,
):
    """Inverse: reduce each recv token's local-expert outputs with routing
    weights back into out_tok (the combine input staging). Warp-partitioned over
    hidden; out_tok[recv_t][e] = sum_{k: slot_k valid} wts[k]*packed_x[slot_k][e]."""
    assert hidden_elem_size == 2, "stdmoe convert is bf16-only"
    nbytes = hidden_dim * hidden_elem_size
    n_i32 = nbytes // 4

    @flyc.kernel(known_block_size=[warp_num_per_block * WAVE, 1, 1])
    def convert_comb(
        addr_out_tok: Int64,
        addr_out_wts: Int64,
        addr_total_recv: Int64,
        addr_packed_x: Int64,
        addr_slot_map: Int64,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane = tid & LANE_MASK
        warp = tid >> LOG2_WAVE
        global_warp_id = bid * warp_num_per_block + warp
        global_warp_num = block_num * warp_num_per_block

        rsrc_out_wts = create_buffer_resource_from_addr(addr_out_wts)
        rsrc_total_recv = create_buffer_resource_from_addr(addr_total_recv)

        total_recv = buffer_load(rsrc_total_recv, 0, vec_width=1, dtype=T.i32())
        safe_recv = arith.select(
            total_recv == arith.constant(0), arith.constant(1), total_recv
        )
        warps_per_tok = (
            arith.constant(global_warp_num) + safe_recv - arith.constant(1)
        ) // safe_recv
        units_per_warp = (
            arith.constant(n_i32) + warps_per_tok - arith.constant(1)
        ) // warps_per_tok
        stage_total = total_recv * warps_per_tok
        for stage_idx in range(global_warp_id, stage_total, global_warp_num):
            recv_tok = stage_idx // warps_per_tok
            part_id = stage_idx % warps_per_tok
            unit_base = part_id * units_per_warp
            slot_map_base = recv_tok * experts_per_token
            expert_rsrcs = []
            expert_valids = []
            expert_weights = []
            for k_slot in range_constexpr(experts_per_token):
                slot = P.load_i64_acquire(
                    fx.Int64(addr_slot_map)
                    + fx.Int64(slot_map_base + k_slot) * fx.Int64(8)
                )
                valid = slot != arith.constant(-1, type=T.i64())
                safe_slot = arith.select(valid, slot, arith.constant(0, type=T.i64()))
                x_addr = fx.Int64(addr_packed_x) + safe_slot * fx.Int64(nbytes)
                expert_rsrcs.append(create_buffer_resource_from_addr(x_addr))
                expert_valids.append(valid)
                expert_weights.append(
                    buffer_load(
                        rsrc_out_wts, slot_map_base + k_slot, vec_width=1, dtype=T.f32()
                    )
                )
            rsrc_out = create_buffer_resource_from_addr(
                fx.Int64(addr_out_tok) + fx.Int64(recv_tok) * fx.Int64(nbytes)
            )
            rem = arith.constant(n_i32) - unit_base
            eff = arith.select(rem < units_per_warp, rem, units_per_warp)

            def _one(off):
                acc = _to_accum2(arith.constant(0))
                for k_slot in range_constexpr(experts_per_token):
                    v = buffer_load(
                        expert_rsrcs[k_slot], off, vec_width=1, dtype=T.i32()
                    )
                    weight_val = arith.select(
                        expert_valids[k_slot],
                        expert_weights[k_slot],
                        arith.constant(0.0, type=T.f32()),
                    )
                    # v2f32 vector * f32 scalar (broadcast), matching the
                    # FlyDSL reference _weighted_accum_experts.
                    acc = acc + _to_accum2(v) * weight_val
                buffer_store(_from_accum2(acc), rsrc_out, off)

            def _loop():
                for u in range(lane, eff, WAVE):
                    _one(unit_base + u)

            _loop()

    @flyc.jit
    def run(
        addr_out_tok: Int64,
        addr_out_wts: Int64,
        addr_total_recv: Int64,
        addr_packed_x: Int64,
        addr_slot_map: Int64,
        stream=fx.Stream(None),
    ):
        convert_comb(
            addr_out_tok, addr_out_wts, addr_total_recv, addr_packed_x, addr_slot_map
        ).launch(
            grid=(block_num, 1, 1),
            block=[warp_num_per_block * WAVE, 1, 1],
            stream=stream,
        )

    return run


# ── local expert count ────────────────────────────────────────────────────


def make_local_expert_count(
    *, rank, experts_per_rank, experts_per_token, block_num, warp_num_per_block
):
    expert_base = rank * experts_per_rank
    block_size = warp_num_per_block * WAVE

    @flyc.kernel(known_block_size=[block_size, 1, 1])
    def local_expert_count_kernel(
        addr_out_idx: Int64, addr_total_recv: Int64, addr_count: Int64
    ):
        global_thread_id = fx.block_idx.x * block_size + fx.thread_idx.x
        global_thread_num = block_num * block_size
        rsrc_out_idx = create_buffer_resource_from_addr(addr_out_idx)
        rsrc_total_recv = create_buffer_resource_from_addr(addr_total_recv)
        limit = (
            buffer_load(rsrc_total_recv, 0, vec_width=1, dtype=T.i32())
            * experts_per_token
        )
        for i in range(global_thread_id, limit, global_thread_num):
            local_expert = (
                buffer_load(rsrc_out_idx, i, vec_width=1, dtype=T.i32()) - expert_base
            )
            if local_expert >= 0:
                if local_expert < experts_per_rank:
                    P.atomic_add_global(
                        fx.Int64(addr_count) + fx.Int64(local_expert) * fx.Int64(4),
                        fx.Int32(1),
                    )

    @flyc.jit
    def run(
        addr_out_idx: Int64,
        addr_total_recv: Int64,
        addr_count: Int64,
        stream=fx.Stream(None),
    ):
        local_expert_count_kernel(addr_out_idx, addr_total_recv, addr_count).launch(
            grid=(block_num, 1, 1), block=[block_size, 1, 1], stream=stream
        )

    return run
