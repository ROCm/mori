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
"""Lever 2: GEMM2 items start in GEMM1's tail, inside the one-launch kernel (``fused``), with no grid barrier
between the two GEMMs.

A GEMM2 row tile (``bm`` rows of one local expert, ``gemm2.tile_find``'s numbering) is ready when every GEMM1 tile
over its rows is done: per row tile a counter, target = its GEMM1 m-tiles x GEMM1 n-tiles.

* GEMM1 (producer): the epilogue's stores (fp8 rows and E8M0 scales) are written through (``sc0 sc1``, as example
  11's send stores), so a retired store is in memory, not only in the writer XCD's L2. A tile is published one tile
  late: after the next tile's K loop (every wave ``s_waitcnt vmcnt(0)`` + a workgroup barrier, where its own stores
  retired long ago) thread 0 adds 1 to the row tile's counter (agent atomic); the add that completes the row tile
  appends it to the ready queue and sets its ``done`` word. After its last tile a workgroup publishes the pending one
  the same way.
* GEMM2 (consumer): workers take tickets (agent atomic); ticket t is row tile ``t // n_blocks`` (row order), column
  block ``t % n_blocks``; thread 0 spins (system-scope loads) until that row tile's ``done`` word is set. A row
  tile's lines are first read after its word is: no stale line can be in the reader's L2 (the launch invalidated
  L2, and nothing reads those rows before), so no acquire is needed.
* The state is reset after handoff B (``fused``), so a call starts from zeros.

State (int32 words at a fixed address, ``BMX`` = row tiles at most):
``[cnt: BMX][queue: BMX, slot = row tile + 1][tail][31 pad][head][31 pad][done: BMX]``; done: row tile r's word
is 1 once it is published.
"""

import flydsl.expr as fx
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ._vendor import comm_ops
from ._vendor.buffer_ops import buffer_store
from ._vendor.gemm_util import _e8m0_scale, _group_absmax, wait_lds_barrier

from .tile_hoist import opaque_lane, quad_absmax, uniform_i32

#: sc0 | sc1: written through to memory (example 11's ``SEND_CM``)
WT_CM = 1 | 16


def l2_bmx(recv_cap, experts, *, bm):
    """Row tiles at most: every expert's rows padded to ``bm`` (the GEMM2 item's rows, the row tile's height)."""
    return (int(recv_cap) + bm - 1) // bm + int(experts) + 1


def l2_words(bmx):
    return 3 * bmx + 64


def off_done(bmx):
    """The per-row-tile published flags."""
    return 2 * bmx + 64


def off_q(bmx):
    return bmx


def off_tail(bmx):
    return 2 * bmx


def off_head(bmx):
    return 2 * bmx + 32


def _a(base, word):
    return fx.Int64(base) + fx.Int64(word) * fx.Int64(4)


# --- GEMM1 side -------------------------------------------------------------------------------------------------


def l2_width(experts):
    """``l2_table``'s layout: 64 (a word a value), or 128 for 65-128 experts (16-bit values, same 192 words)."""
    return 64 if experts <= 64 else 128


def l2_table(ete_addr, lane, lds_i32_addr, scan, *, sbm, experts, bm):
    """Wave 0, after the layout (its tables are acquired): per local expert e (lane e) its first m-tile, its m-tiles
    and its first GEMM2 row tile -> LDS words e, 64 + e, 128 + e. ``gemm2.tile_table``'s numbering from the same
    ``expert_tile_end``; ``scan`` is its ``_wave_inclusive_scan_i32``."""
    if experts > 64:
        return _l2_table2(
            ete_addr, lane, lds_i32_addr, scan, sbm=sbm, experts=experts, bm=bm
        )
    ok = lane < fx.Int32(experts)
    li = ok.select(lane, fx.Int32(0))
    lp = (li > fx.Int32(0)).select(li - fx.Int32(1), fx.Int32(0))
    end_l = fx.Int32(comm_ops.load_i32_global_system(_a(ete_addr, li)))
    prev_l = (ok & (lane > fx.Int32(0))).select(
        fx.Int32(comm_ops.load_i32_global_system(_a(ete_addr, lp))), fx.Int32(0)
    )
    tiles_m = ok.select(end_l - prev_l, fx.Int32(0))
    tiles2 = (tiles_m * fx.Int32(sbm) + fx.Int32(bm - 1)) >> fx.Int32(
        bm.bit_length() - 1
    )
    cum = scan(tiles2, lane)
    comm_ops.store_i32_lds(_a(lds_i32_addr, lane), prev_l)
    comm_ops.store_i32_lds(_a(lds_i32_addr, fx.Int32(64) + lane), tiles_m)
    comm_ops.store_i32_lds(_a(lds_i32_addr, fx.Int32(128) + lane), cum - tiles2)


def _l2_table2(ete_addr, lane, lds_i32_addr, scan, *, sbm, experts, bm):
    """``l2_table`` for 65-128 experts in the same 192 words: word e = first m-tile | m-tiles << 16, word
    128 + l = first row tiles of experts l | 64 + l << 16 (lane l holds both, the scan carried).
    """
    carry = fx.Int32(0)
    bm0 = []
    for c in range(2):
        e = lane + fx.Int32(64 * c)
        ok = e < fx.Int32(experts)
        li = ok.select(e, fx.Int32(0))
        lp = (li > fx.Int32(0)).select(li - fx.Int32(1), fx.Int32(0))
        end_l = fx.Int32(comm_ops.load_i32_global_system(_a(ete_addr, li)))
        prev_l = (ok & (e > fx.Int32(0))).select(
            fx.Int32(comm_ops.load_i32_global_system(_a(ete_addr, lp))), fx.Int32(0)
        )
        tiles_m = ok.select(end_l - prev_l, fx.Int32(0))
        tiles2 = (tiles_m * fx.Int32(sbm) + fx.Int32(bm - 1)) >> fx.Int32(
            bm.bit_length() - 1
        )
        cum = scan(tiles2, lane) + carry
        comm_ops.store_i32_lds(_a(lds_i32_addr, e), prev_l | (tiles_m << fx.Int32(16)))
        bm0.append(cum - tiles2)
        carry = fx.Int32(
            rocdl.readfirstlane(
                T.i32, fx.Int32(rocdl.ds_bpermute(T.i32, fx.Int32(63 * 4), cum))
            )
        )
    comm_ops.store_i32_lds(
        _a(lds_i32_addr, fx.Int32(128) + lane), bm0[0] | (bm0[1] << fx.Int32(16))
    )


def l2_lds(lds_i32_addr, word):
    return fx.Int32(comm_ops.load_i32_lds(_a(lds_i32_addr, word)))


def l2_row_tile(m_tile, expert, lds_i32_addr, *, sbm, n_tiles, bm, w=64):
    """(row tile, its counter target) of a GEMM1 tile of m-tile ``m_tile`` (local expert ``expert``); ``w``:
    ``l2_width``."""
    if w > 64:
        pt = l2_lds(lds_i32_addr, expert)
        prev, tiles_m = pt & fx.Int32(0xFFFF), pt.shrui(fx.Int32(16))
        bw = l2_lds(lds_i32_addr, fx.Int32(128) + (expert & fx.Int32(63)))
        bm0 = (expert < fx.Int32(64)).select(
            bw & fx.Int32(0xFFFF), bw.shrui(fx.Int32(16))
        )
    else:
        prev = l2_lds(lds_i32_addr, expert)
        tiles_m = l2_lds(lds_i32_addr, fx.Int32(64) + expert)
        bm0 = l2_lds(lds_i32_addr, fx.Int32(128) + expert)
    g = bm // sbm
    t_in = (m_tile - prev) // fx.Int32(g)
    left = tiles_m - t_in * fx.Int32(g)
    n_m = (left < fx.Int32(g)).select(left, fx.Int32(g))
    return bm0 + t_in, n_m * fx.Int32(n_tiles)


def l2_add(state, word, v):
    """Agent-scope fetch-and-add on a state word."""
    return fx.Int32(comm_ops.atomic_add_agent(_a(state, word), fx.Int32(v)))


def l2_poll(state, word):
    """System-scope load of a state word (a spin's read)."""
    return fx.Int32(comm_ops.load_i32_global_system(_a(state, word)))


def store_quant_wt(
    epi,
    tile_i32,
    tile_row_base_i32,
    n_tile_base_i32,
    cbase,
    cptr,
    cs_tile_n,
    remat,
    lean=0,
    rows=0,
):
    """:func:`.tile_hoist.store_quant_remat` (= aiter's ``SiluQuantEpilogue._store_quant_vec8`` with the lane id from
    ``opaque_lane`` when ``remat``) with both stores written through (``WT_CM``): the same values to the same
    addresses (the tile view's and the scale view's own buffer resources), only the cache policy differs.
    ``rows`` (0 = the tile's): the C tile's first ``rows`` rows only.
    """
    EVEC = 8
    NLANE = cs_tile_n // EVEC
    assert 64 % NLANE == 0 and NLANE * EVEC == cs_tile_n
    tx = opaque_lane() if remat else fx.Int32(fx.thread_idx.x)
    c64 = fx.Int32(64)
    if lean:
        tile_i32 = uniform_i32(tile_i32)
    n32 = fx.Int32(epi._sorted_scale_cols_i32 * 32)
    rows_per_iter = epi._num_waves * 64 // NLANE
    mlane = tx // fx.Int32(NLANE)
    nlane = tx % fx.Int32(NLANE)
    n_rows = rows or epi._sort_block_m
    m_reps = n_rows // rows_per_iter
    assert m_reps * rows_per_iter == n_rows
    out_tile_base = n_tile_base_i32 // fx.Int32(2) - cbase
    out_vec = epi._tile_out(tile_i32, fx.Int32, unit_elems=2)
    out_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(out_vec))
    sc_rsrc = fx.rocdl.get_buffer_rsrc(fx.get_iter(epi._out_scale_rsrc))
    col0 = nlane * fx.Int32(EVEC)
    gcol = out_tile_base + col0
    is_writer = (nlane & fx.Int32(3)) == fx.Int32(0)
    col_s = gcol >> fx.Int32(5)
    d3 = col_s >> fx.Int32(3)
    d4 = (col_s >> fx.Int32(2)) & fx.Int32(1)
    d5 = col_s & fx.Int32(3)
    for mr in range_constexpr(m_reps):
        row = fx.Int32(mr * rows_per_iter) + mlane
        row_g, valid, out_row_base = epi._row_target(tile_i32, tile_row_base_i32, row)
        idx = row * fx.Int32(cs_tile_n) + col0
        f32_iter = fx.recast_iter(
            fx.Float32, fx.add_offset(cptr, fx.make_int_tuple(idx))
        )
        frag = fx.make_view(f32_iter, fx.make_layout(EVEC, 1)).load()
        vals = [frag[i] for i in range_constexpr(EVEC)]
        m = quad_absmax(vals) if lean else _group_absmax(vals, (1, 2), c64)
        e8m0_v, quant_scale = _e8m0_scale(m)
        words = []
        for w in range_constexpr(2):
            sc = [vals[w * 4 + i] * quant_scale for i in range_constexpr(4)]
            # lean: the second pack overwrites the high word, so any ``old`` gives the same word
            seed = sc[0].bitcast(fx.Int32) if lean else fx.Int32(0)
            packed = rocdl.cvt_pk_fp8_f32(T.i32, sc[0], sc[1], seed, 0)
            packed = rocdl.cvt_pk_fp8_f32(T.i32, sc[2], sc[3], packed, 1)
            words.append(fx.Int32(packed))
        d0 = row_g >> fx.Int32(5)
        d1 = (row_g >> fx.Int32(4)) & fx.Int32(1)
        d2 = row_g & fx.Int32(15)
        byte_off = (
            d0 * n32
            + d3 * fx.Int32(256)
            + d5 * fx.Int32(64)
            + d2 * fx.Int32(4)
            + d4 * fx.Int32(2)
            + d1
        )
        byte_off = is_writer.select(byte_off, fx.Int32(0x40000000))
        out_byte = out_row_base + gcol
        out_byte = valid.select(out_byte, fx.Int32(0x40000000))
        # buf_copy_store(out_vec, out_byte // 8, ..., unit_elems=2): an 8-byte unit at byte (out_byte // 8) * 8
        buffer_store(
            Vec.from_elements(words, fx.Int32),
            out_rsrc,
            (out_byte // fx.Int32(8)) * fx.Int32(8),
            cache_modifier=WT_CM,
            offset_is_bytes=True,
        )
        buffer_store(
            e8m0_v.to(fx.Int8),
            sc_rsrc,
            byte_off,
            cache_modifier=WT_CM,
            offset_is_bytes=True,
        )
    wait_lds_barrier()


# The GEMM2 side's ticket loop and spin are in gemm2's kernel body (its ``l2_add`` on the head word): a dynamic loop
# must be in the kernel body.
