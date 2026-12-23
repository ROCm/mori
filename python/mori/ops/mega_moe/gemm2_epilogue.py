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
"""GEMM2's epilogue: an item's rows, weighted by their routing weights and rounded, into the send buffer ``S``.

A row's place in ``S`` comes from the cells' table; rows past the end of ``S`` go straight into their token rank's
``comb_inp``. Every store is written through, so once it has retired the copy engine may read it: the item then counts
each of its m-tiles toward the m-tile's chunk, and a chunk whose every item has counted can be sent (``gemm2_return``).

- **fp8 rows**: a wave's columns of an N-half are whole 1x32 groups, so values are weighted and quantised in
  registers; the rows are staged in LDS and copied out 16 bytes a lane, the e8m0 bytes behind the row.
- **bf16 rows**: ``bf16(f32(acc) * f32(weight))``, from the registers straight to ``S``.

Builds that merge return rows extend this in ``gemm2_merge``."""

from types import SimpleNamespace

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..gemm_ar.kernels_fused import _permlane16_swap
from ._vendor import comm_ops
from ._vendor.buffer_ops import (
    buffer_store,
    create_buffer_resource_from_addr,
)
from ._vendor.mxfp4_gemm_common import _fabs_f32 as fabs_f32
from ._vendor.mxfp4_gemm_common import global_typed_ptr, lds_typed_ptr
from .combine import INV_P2P, call_number
from .device import (
    WRITE_THROUGH,
    dpp_mov,
    lane_ids,
    maxnum,
    opaque_uniform,
    uniform_i32,
    uniform_i64,
)
from .gemm2_common import (
    CDONE_STRIDE,
    DIRECT,
    K_MASK,
    K_SHIFT,
    TOK_MASK,
    Part,
    ld_lds_v4,
    lds_barrier,
    spin_ge_from,
    wait_consumed,
)

#: DPP: the lane 8 away in the 16-lane row
_ROR_8 = 0x128


def e8m0_of(amax):
    """The e8m0 scale of an fp8 1x32 group with absolute maximum ``amax``: the smallest power of two that fits ``amax / 448``,
    at most 255; 0 for 0. The working value's sign is 0, so ``(bits + 0x7FFFFF) >> 23`` rounds its exponent up.
    """
    working_bits = (amax * fx.Int32(0x3B124925).bitcast(fx.Float32)).bitcast(fx.Int32)
    e8m0 = (working_bits + fx.Int32(0x7FFFFF)).shrui(fx.Int32(23))
    return (e8m0 > fx.Int32(0xFF)).select(fx.Int32(0xFF), e8m0)


def pack_fp8(v, scale):
    """Four f32 as one i32 of fp8 values under the group's scale (its e8m0 as an f32)."""
    ty = T.vec(2, T.i16)
    # (the first pack's ``old`` is undef: the second one writes the other half)
    lo = rocdl.cvt_scalef32_pk_fp8_f32(
        ty,
        _llvm.mlir_undef(ty),
        v[0].ir_value(),
        v[1].ir_value(),
        scale.ir_value(),
        0,
    )
    hi = rocdl.cvt_scalef32_pk_fp8_f32(
        ty, lo, v[2].ir_value(), v[3].ir_value(), scale.ir_value(), 1
    )
    return fx.Vector(hi).bitcast(fx.Int32)[0]


class Epilogue(Part):
    """``item``: the accumulators of its halves ``frags[h] = (columns 0.., columns N/2..)``, None for a half item's second;
    ``row_base``, ``n_rows`` (up to the end of the expert's m-tiles, padding included), ``block_n``, ``desc``
    (:meth:`descriptors`) and ``late``, when it claims its next ticket (``Tickets``). ``r``: what the epilogue keeps of it.
    """

    def __init__(self, cf, ka, cells, tickets):
        super().__init__(cf, ka)
        self.cells, self.tickets = cells, tickets

    def guard(self, tid):
        """``S`` is rewritten by the epilogue, so every peer must have read the last call, and then the copy engines have too:
        whether thread ``tid`` watches a peer, and the address of the peer's word."""
        cf = self.cf
        watches = (tid < fx.Int32(cf.npes)) & (tid != fx.Int32(cf.rank))
        return watches, (
            fx.Int64(self.ka.send_base)
            + opaque_uniform(fx.Int64(cf.layout.off_done))
            + fx.Int64(watches.select(tid, fx.Int32(0))) * fx.Int64(4)
        )

    def descriptors(self, row_base, n_rows):
        """The epilogue's first loads, issued under the last MFMAs: a row's srcmap word and weight, a row a thread; the guard's
        word and the value it has to reach (relaxed loads; later epilogues pass at once).
        """
        cf, ka = self.cf, self.ka
        tid = lane_ids()[0]
        row = tid % fx.Int32(cf.BLOCK_M)
        in_tile = (row < n_rows) & (tid < fx.Int32(cf.BLOCK_M))
        at = row_base + in_tile.select(row, fx.Int32(0))
        counter = opaque_uniform(fx.Int64(cf.layout.off_counter))
        return (
            fx.Int32(global_typed_ptr(ka.srcmap, T.i32)[at]),
            fx.Float32(global_typed_ptr(ka.weights, T.f32)[at]),
            fx.Int32(comm_ops.load_i32_global_system(self.guard(tid)[1])),
            fx.Int32(comm_ops.load_i32_global_system(fx.Int64(ka.send_base) + counter)),
        )

    @comm_ops.traced
    def run(self, item):
        cf, ka = self.cf, self.ka
        tid, lane, wave, wave_m, wave_n = lane_ids()
        r = SimpleNamespace(tid=tid, lane=lane, wave=wave, wave_m=wave_m, wave_n=wave_n)
        g_lane, done_a = self.guard(r.tid)
        r.packed, r.weight, done_v, consumed = item.desc
        # the row descriptors, a row a thread
        r.row = tid % fx.Int32(cf.BLOCK_M)
        r.in_tile = (r.row < item.n_rows) & (tid < fx.Int32(cf.BLOCK_M))
        grow = item.row_base + r.in_tile.select(r.row, fx.Int32(0))
        r.place, bad = self.cells.place_of(
            r.packed, grow, r.in_tile, item.row_base, lane
        )
        if (bad != fx.Int32(0)) & (item.block_n == fx.Int32(0)):
            comm_ops.atomic_add_agent(fx.Int64(ka.stats) + fx.Int64(4), fx.Int32(1))
        self.mark_rows(r)
        if tid < fx.Int32(cf.BLOCK_M):
            self.keep_rows(r)
        if g_lane:
            spin_ge_from(done_a, done_v, consumed)
        lds_barrier()
        self.claim(item, r)
        r.send = create_buffer_resource_from_addr(
            fx.Int64(ka.send_base), num_records_bytes=cf.send_bytes
        )
        self.store_and_publish(item, r)

    # --- what a merging build extends ---

    def mark_rows(self, r):
        """Before the row tables: the rows' part in merging."""

    def keep_rows(self, r):
        """A thread's row descriptor into LDS: its place in ``S``, its srcmap word, its weight."""
        lds_typed_ptr(self.lds("E_place"), T.i32)[r.row] = r.place
        lds_typed_ptr(self.lds("E_src"), T.i32)[r.row] = r.packed
        lds_typed_ptr(self.lds("E_wts"), T.f32)[r.row] = r.weight

    def claim(self, item, r):
        """The next ticket of a late item, in flight under the quant and the stores."""
        if item.late is not None:
            r.ticket = self.tickets.next(item.late, 1)

    def after_first_half(self, item, r):
        """Behind the first half's stores."""

    def stored_now(self, row, place):
        """bf16 rows: whether tile row ``row`` goes to its ``place`` in ``S`` with its half."""
        return place >= fx.Int32(0)

    def keep_own(self, row, place, chunks):
        """bf16 rows: what a lane has of a row that does not, (16 bytes, byte of the item's columns) each."""

    def store_and_publish(self, item, r):
        self.store_halves(item, r)
        self.publish(item, r)

    # --- the stores ---

    @comm_ops.traced
    def store_halves(self, item, r):
        cf = self.cf
        self.store_half(item, r, 0)
        self.after_first_half(item, r)
        if const_expr(item.frags[1] is None):
            pass
        elif const_expr(cf.PAD_SKIP):
            if item.n_rows > fx.Int32(cf.HALF_M):
                self.store_half(item, r, 1)
        else:
            self.store_half(item, r, 1)

    def store_half(self, item, r, h):
        if self.cf.B16:
            self.copy_bf16(item, r, h)
            return
        if h > 0:
            lds_barrier()
        self.quant_fp8(item, r, h)
        lds_barrier()
        self.copy_fp8(item, r, h)

    def quant_fp8(self, item, r, h):
        """Half ``h`` weighted and quantised to fp8 1x32 into the stage, its e8m0 bytes into ``E_scale``.

        Accumulator (ti, j) holds row 16 ti + lane % 16 and columns 16 j + 4 (lane // 16) + 0..3 of the wave's columns of an
        N-half: a lane has 8 values of a row's group (column tiles 2 jp, 2 jp + 1) and the row's 4 lanes are 16 apart. Row
        tiles go in pairs: the pair's 4 groups of a row (g = 2 tt + n) are reduced over those lanes by reduce-scatter
        (lane ^ 32 keeps by bit 5, lane ^ 16 by bit 4), so lane q = lane // 16 owns group q and computes its e8m0; the four
        scales come back through LDS."""
        cf = self.cf
        assert cf.N_TILES_A % 2 == 0
        frags = item.frags[h]
        lane = r.lane
        n_pair = cf.N_TILES_B // 2  # groups of a wave per N-half
        stage = lds_typed_ptr(self.lds("E_stage"), T.i32, align=4)
        sc_p = lds_typed_ptr(self.lds("E_scale"), T.i8, align=1)
        wt_p = lds_typed_ptr(self.lds("E_wts"), T.f32)
        # (B_lds_next_1 is free: its reads drained at the epilogue's first barrier, rewritten after publish)
        scratch = self.lds("B_lds_next_1") + r.wave * fx.Int32(256 * n_pair)
        q = lane // fx.Int32(16)
        l16 = lane % fx.Int32(16)
        row_l = r.wave_m * (cf.N_TILES_A * 16) + l16
        # the lane's stage word; the (row tile, N-half, column tile) part is the ds_write's constant offset
        st_w = (
            row_l * fx.Int32(cf.STAGE_ROW // 4)
            + r.wave_n * fx.Int32(cf.N_TILES_B * 4)
            + q
        )
        x32 = (lane + fx.Int32(32)) & fx.Int32(63)  # lane ^ 32
        x16 = lane + fx.Int32(16) - ((lane & fx.Int32(16)) << 1)  # lane ^ 16
        hi32 = (lane & fx.Int32(32)) != fx.Int32(0)
        hi16 = (lane & fx.Int32(16)) != fx.Int32(0)

        def of_lane(v, src):
            v = fx.Int32(v.bitcast(fx.Int32))
            v = rocdl.ds_bpermute(T.i32, src * fx.Int32(4), v)
            return fx.Int32(v).bitcast(fx.Float32)

        for tp in range(cf.N_TILES_A // 2):
            grp = (2 * tp, 2 * tp + 1)
            ws = [
                fx.Float32(wt_p[fx.Int32(h * cf.HALF_M + ti * 16) + row_l])
                for ti in grp
            ]
            for jp in range(n_pair):
                # this lane's maxima of the pair's 4 groups: max|acc| * |w| == max|acc * w| (rounding is monotonic)
                am = []
                for tt, ti in enumerate(grp):
                    aw = fabs_f32(ws[tt])
                    for n in range(2):
                        a = None
                        for j in (2 * jp, 2 * jp + 1):
                            v = Vec(frags[n][cf.acc(ti, j)])
                            for k in range(4):
                                x = fabs_f32(v[k])
                                a = x if a is None else maxnum(a, x)
                        am.append(a * aw)
                # 4 -> 2 -> 1 groups a lane
                keep = [hi32.select(am[k + 2], am[k]) for k in (0, 1)]
                send = [hi32.select(am[k], am[k + 2]) for k in (0, 1)]
                am2 = [maxnum(keep[k], of_lane(send[k], x32)) for k in (0, 1)]
                keep0 = hi16.select(am2[1], am2[0])
                send0 = hi16.select(am2[0], am2[1])
                e8m0 = e8m0_of(maxnum(keep0, of_lane(send0, x16)))
                # group q: row tile grp[q >> 1], N-half q & 1
                row_o = (
                    row_l + fx.Int32(grp[0] * 16) + (q >> fx.Int32(1)) * fx.Int32(16)
                )
                sc_p[
                    row_o * fx.Int32(cf.SCALES)
                    + r.wave_n * fx.Int32(n_pair)
                    + (q & fx.Int32(1)) * fx.Int32(cf.SCALES // 2)
                    + fx.Int32(jp)
                ] = e8m0.to(fx.Int8)
                sw = scratch + fx.Int32(jp * 256)
                lds_typed_ptr(sw, T.f32)[l16 * fx.Int32(4) + q] = (e8m0 << 23).bitcast(
                    fx.Float32
                )
                scales = ld_lds_v4(sw, l16 * fx.Int32(16), fx.Float32)
                for tt, ti in enumerate(grp):
                    for n in range(2):
                        scale = scales[2 * tt + n]
                        for j in (2 * jp, 2 * jp + 1):
                            v = Vec(frags[n][cf.acc(ti, j)])
                            word = pack_fp8([v[k] * ws[tt] for k in range(4)], scale)
                            at = ti * 16 * cf.STAGE_ROW + n * cf.HALF_N + 16 * j
                            stage[st_w + fx.Int32(at // 4)] = word

    def copy_fp8(self, item, r, h):
        """The wave's rows of the staged half into ``S``, ``ROWS_STORE`` a store: 16 bytes a lane, the e8m0 bytes by the
        row's first lane."""
        cf = self.cf
        place_p = lds_typed_ptr(self.lds("E_place"), T.i32)
        sub = r.lane // fx.Int32(cf.ROW_LANES)
        col = (r.lane % fx.Int32(cf.ROW_LANES)) * fx.Int32(16)
        lead = (r.lane % fx.Int32(cf.ROW_LANES)) == fx.Int32(0)
        payload_b = item.block_n * fx.Int32(cf.BLOCK_N) + col
        scales_b = fx.Int32(cf.N) + item.block_n * fx.Int32(cf.SCALES)
        for it in range(cf.STORES):
            row = r.wave * fx.Int32(cf.WAVE_ROWS) + fx.Int32(cf.ROWS_STORE * it) + sub
            place = fx.Int32(place_p[fx.Int32(h * cf.HALF_M) + row])
            payload = ld_lds_v4(self.lds("E_stage"), row * cf.STAGE_ROW + col)
            scales = ld_lds_v4(self.lds("E_scale"), row * cf.SCALES, n=cf.SCALES // 4)
            base = place * fx.Int32(cf.row_bytes)
            ok = place >= fx.Int32(0)
            store_at(
                r.send, payload, ok.select(base + payload_b, fx.Int32(cf.send_end))
            )
            store_at(
                r.send,
                scales,
                (ok & lead).select(base + scales_b, fx.Int32(cf.send_end)),
            )
            pieces = ((payload, payload_b, None), (scales, scales_b, lead))
            self.direct_rows(item, r, h, it, sub, pieces, lead)

    @comm_ops.traced
    def direct_rows(self, item, r, h, it, sub, pieces, lead):
        """The rows of store ``it`` that lie past the end of ``S``, straight to their token rank."""
        cf = self.cf
        place_p = lds_typed_ptr(self.lds("E_place"), T.i32)
        src_p = lds_typed_ptr(self.lds("E_src"), T.i32)
        for i in range_constexpr(cf.ROWS_STORE):
            row = (
                fx.Int32(h * cf.HALF_M)
                + r.wave * fx.Int32(cf.WAVE_ROWS)
                + fx.Int32(cf.ROWS_STORE * it + i)
            )
            if uniform_i32(place_p[row]) == fx.Int32(DIRECT):
                packed = uniform_i32(src_p[row])
                self._direct_row(packed, item.block_n, sub == fx.Int32(i), pieces, lead)

    @comm_ops.traced
    def _direct_row(self, packed, block_n, mine, pieces, lead):
        """One row's columns into ``comb_inp[slot]`` of its token rank, and that rank's ``inv[slot]`` = ``INV_P2P``, by the
        lanes ``mine``. ``pieces``: (value, byte of the row, which of those lanes store it, None: all); ``lead``: the lane of
        an item's first column."""
        import mori.cco.device.flydsl as cco

        cf, ka = self.cf, self.ka
        pe, slot = self.owner_slot(packed)
        peer = uniform_i64(global_typed_ptr(ka.p2p, T.i64, align=8)[pe])
        w = cco.Window(ka.win)
        # not before that rank has read the last call's comb_inp and inv
        if pe != fx.Int32(cf.rank):
            call = call_number(w, cf.rank, cf.layout)
            wait_consumed(w, pe, call, layout=cf.layout, rank=cf.rank)
        buf = create_buffer_resource_from_addr(peer, num_records_bytes=cf.comb_bytes)
        base = slot * fx.Int32(cf.row_bytes)
        for v, at, part in pieces:
            who = mine if part is None else mine & part
            store_at(buf, v, who.select(base + at, fx.Int32(cf.comb_bytes)))
        if (block_n == fx.Int32(0)) & mine & lead:
            comm_ops.store_i32_global_system_monotonic(
                fx.Int64(w.lsa_ptr(pe, cf.layout.off_inv))
                + fx.Int64(slot) * fx.Int64(4),
                fx.Int32(INV_P2P),
            )

    def owner_slot(self, packed):
        """(the token's rank, the row's slot there) of a srcmap word."""
        cf = self.cf
        t = packed & fx.Int32(TOK_MASK)
        k = packed.shrui(fx.Int32(K_SHIFT)) & fx.Int32(K_MASK)
        slot = (t & fx.Int32(cf.max_tok - 1)) * fx.Int32(cf.topk) + k
        return t >> fx.Int32(cf.LOG2_TOK), slot

    @comm_ops.traced
    def copy_bf16(self, item, r, h):
        """Half ``h``, weighted in f32 and rounded once to bf16, to its rows' places. A lane has a row's columns
        16 j + 4 (lane // 16) + 0..3: lanes 16 apart swap, so a lane has eight adjacent ones, 16 bytes. With ``WIDE`` lanes 8
        apart swap too, so a store has whole 128-byte lines, 8 rows of them; else it has 64 bytes of 16 rows.
        """
        cf = self.cf
        place_p = lds_typed_ptr(self.lds("E_place"), T.i32)
        src_p = lds_typed_ptr(self.lds("E_src"), T.i32)
        wt_p = lds_typed_ptr(self.lds("E_wts"), T.f32)
        g = r.lane // fx.Int32(16)
        base = item.block_n * fx.Int32(2 * cf.BLOCK_N)
        for ti in range_constexpr(cf.N_TILES_A):
            row0 = fx.Int32(h * cf.HALF_M + ti * 16) + r.wave_m * fx.Int32(
                cf.A_GRP_ROWS
            )
            row = row0 + r.lane % fx.Int32(16)
            place = fx.Int32(place_p[row])
            weight = fx.Float32(wt_p[row])
            chunks = []
            for n in range_constexpr(2):
                for jp in range_constexpr(cf.N_TILES_B // 2):
                    dw = []
                    for j in (2 * jp, 2 * jp + 1):
                        v = Vec(item.frags[h][n][cf.acc(ti, j)])
                        v = Vec.from_elements(
                            [v[k] * weight for k in range(4)], fx.Float32
                        )
                        dw.append(v.to(fx.BFloat16).bitcast(fx.Int32))
                    (a, c), (b, d) = (
                        _permlane16_swap(dw[0][k], dw[1][k]) for k in (0, 1)
                    )
                    col = (
                        fx.Int32(n * cf.HALF_N + jp * 32)
                        + r.wave_n * fx.Int32(cf.B_GRP_ROWS)
                        + (g % fx.Int32(2)) * fx.Int32(16)
                        + g // fx.Int32(2) * fx.Int32(8)
                    )
                    chunks.append(
                        (Vec.from_elements([a, b, c, d], fx.Int32), col * fx.Int32(2))
                    )
            self.keep_own(row, place, chunks)
            pieces = [(v, base + at, None) for v, at in chunks]
            lead = chunks[0][1] == fx.Int32(0)
            now = self.stored_now(row, place)
            stores = [(v, at, place, now) for v, at, _ in pieces]
            if const_expr(cf.WIDE):
                # the row 8 lanes away, and its half of each line
                low = r.lane % fx.Int32(16) < fx.Int32(8)
                row_2 = row + low.select(fx.Int32(8), fx.Int32(-8))
                place_2 = fx.Int32(place_p[row_2])
                now_2 = self.stored_now(row_2, place_2)
                stores = []
                for q in range_constexpr(len(pieces) // 2):
                    (x, at_x, _), (y, at_y, _) = pieces[2 * q], pieces[2 * q + 1]
                    at = low.select(at_x, at_y)
                    for v, other, mine in ((x, y, low), (y, x, ~low)):
                        v = [
                            mine.select(fx.Int32(v[k]), dpp_mov(other[k], _ROR_8))
                            for k in range(4)
                        ]
                        ok = (mine & now) | (~mine & now_2)
                        to = mine.select(place, place_2)
                        stores.append((Vec.from_elements(v, fx.Int32), at, to, ok))
            for v, at, to, ok in stores:
                at = to * fx.Int32(cf.row_bytes) + at
                store_at(r.send, v, ok.select(at, fx.Int32(cf.send_end)))
            past = place == fx.Int32(DIRECT)
            if fx.Int64(rocdl.ballot(T.i64, past)) != fx.Int64(0):
                for i in range(fx.Int32(0), fx.Int32(16), fx.Int32(1)):
                    at = row0 + fx.Int32(i)
                    if uniform_i32(place_p[at]) == fx.Int32(DIRECT):
                        packed = uniform_i32(src_p[at])
                        self._direct_row(packed, item.block_n, row == at, pieces, lead)

    # --- done ---

    @comm_ops.traced
    def publish(self, item, r):
        """Once every wave's stores have retired: the item counts toward the chunk of each of its m-tiles."""
        cf = self.cf
        rocdl.s_waitcnt(vmcnt=0)
        if const_expr(item.late is not None):
            self.tickets.keep(r.ticket, item.late, 1)
        fx.barrier()
        if fx.thread_idx.x == fx.Int32(0):
            tile0 = item.row_base // fx.Int32(cf.TILE_M)
            n = item.n_rows // fx.Int32(cf.TILE_M)
            for i in range_constexpr(cf.BLOCK_M // cf.TILE_M):
                if fx.Int32(i) < n:
                    comm_ops.atomic_add_agent(
                        self.chunk_at(tile0 + fx.Int32(i)), fx.Int32(1)
                    )

    def chunk_at(self, m_tile):
        """The address of the completion counter of ``m_tile``'s chunk."""
        chunk = m_tile // fx.Int32(self.cf.CHUNK_TILES)
        return fx.Int64(self.ka.cdone) + fx.Int64(chunk) * fx.Int64(CDONE_STRIDE * 4)


def store_at(rsrc, v, at):
    """``v`` at byte ``at`` of the buffer, written through; a byte past its end stores nothing."""
    buffer_store(v, rsrc, at, cache_modifier=WRITE_THROUGH, offset_is_bytes=True)
